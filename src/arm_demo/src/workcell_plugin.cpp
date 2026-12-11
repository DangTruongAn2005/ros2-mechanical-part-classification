#include <exception>
#include <functional>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <sstream>

#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/string.hpp>

namespace gazebo
{
class ArmWorkcell : public WorldPlugin
{
public:
  void Load(physics::WorldPtr world, sdf::ElementPtr sdf) override
  {
    world_ = world;
    node_ = gazebo_ros::Node::Get(sdf);
    command_ = node_->create_subscription<std_msgs::msg::String>(
      "command", 10, [this](std_msgs::msg::String::SharedPtr message) {
        std::lock_guard<std::mutex> lock(mutex_);
        pending_commands_.push_back(message->data);
      });
    state_ = node_->create_publisher<std_msgs::msg::String>(
      "grasped", rclcpp::QoS(1).transient_local());
    contacts_ = node_->create_publisher<std_msgs::msg::String>("collision", 10);
    travel_pub_ = node_->create_publisher<std_msgs::msg::Float64>("belt_travel", 10);
    belt_event_ = node_->create_publisher<std_msgs::msg::String>("belt_event", 10);
    world_->Physics()->GetContactManager()->SetNeverDropContacts(true);
    update_ = event::Events::ConnectWorldUpdateBegin(std::bind(&ArmWorkcell::Update, this));
    PublishState("");
  }

private:
  void SetBeltFriction(const std::string &name, double friction)
  {
    auto item = world_->ModelByName(name);
    if (!item || item->GetLinks().empty()) {
      return;
    }
    for (auto collision : item->GetLinks().front()->GetCollisions()) {
      collision->GetSurface()->FrictionPyramid()->SetMuPrimary(friction);
      collision->GetSurface()->FrictionPyramid()->SetMuSecondary(friction);
    }
    if (friction > 0.1) {
      item->SetLinearVel(ignition::math::Vector3d::Zero);
      item->SetAngularVel(ignition::math::Vector3d::Zero);
    }
  }

  void PublishState(const std::string &value)
  {
    std_msgs::msg::String message;
    message.data = value;
    state_->publish(message);
  }

  void Update()
  {
    std::deque<std::string> commands;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      commands.swap(pending_commands_);
    }
    for (const auto &command : commands) {
      if (command.rfind("stop_at:", 0) == 0) {
        try {
          travel_target_ = std::stod(command.substr(8));
          travel_mode_ = true;
          SetRunning(true);
        } catch (const std::exception &) {
          RCLCPP_WARN(node_->get_logger(), "Invalid stop_at command: %s", command.c_str());
        }
        continue;
      }
      if (command != "release") {
        travel_mode_ = false;
      }
      if (command.rfind("batch:", 0) == 0) {
        SetRunning(false);
        belt_items_.clear();
        std::istringstream names(command.substr(6));
        std::string name;
        while (std::getline(names, name, ',')) {
          if (!name.empty()) {
            belt_items_[name] = false;
            SetBeltFriction(name, 1.0);
          }
        }
      } else if (command.rfind("pass:", 0) == 0 || command.rfind("feed:", 0) == 0) {
        belt_items_[command.substr(5)] = command.rfind("pass:", 0) == 0;
        SetRunning(true);
      } else if (command == "run") {
        SetRunning(true);
      } else if (command == "stop") {
        SetRunning(false);
      } else if (command == "release" && grasp_joint_) {
        grasp_joint_->Detach();
        grasp_joint_.reset();
        held_link_->SetGravityMode(true);
        held_link_->SetLinearVel(ignition::math::Vector3d::Zero);
        held_link_->SetAngularVel(ignition::math::Vector3d::Zero);
        held_link_.reset();
        PublishState("");
      }
    }
    const double sim_now = world_->SimTime().Double();
    double step = last_sim_ < 0 ? 0 : sim_now - last_sim_;
    last_sim_ = sim_now;
    if (step < 0 || step > 0.05) {
      step = 0;
    }
    if (belt_running_) {
      travel_ += kBeltSpeed * step;
    }
    if (travel_mode_ && belt_running_ && travel_ >= travel_target_) {
      SetRunning(false);
      travel_mode_ = false;
      std_msgs::msg::String event;
      event.data = "at_target";
      belt_event_->publish(event);
    }
    if (sim_now - last_travel_publish_ >= 0.02 || sim_now < last_travel_publish_) {
      std_msgs::msg::Float64 distance;
      distance.data = travel_;
      travel_pub_->publish(distance);
      last_travel_publish_ = sim_now;
    }
    if (belt_running_ && !travel_mode_) {
      for (const auto &entry : belt_items_) {
        auto item = world_->ModelByName(entry.first);
        if (item && !entry.second && item->WorldPose().Pos().X() <= kStopX) {
          SetRunning(false);
          break;
        }
      }
    }
    for (auto iterator = belt_items_.begin(); belt_running_ && iterator != belt_items_.end();) {
      auto item = world_->ModelByName(iterator->first);
      if (!item || item->GetLinks().empty()) {
        iterator = belt_items_.erase(iterator);
        continue;
      }
      if (item && !item->GetLinks().empty() && item->WorldPose().Pos().Z() < 0.75) {
        item->SetAutoDisable(false);
        item->SetEnabled(true);
        auto link = item->GetLinks().front();
        auto velocity = link->WorldLinearVel();
        const double end = (iterator->second || travel_mode_) ? -0.31 : kStopX;
        velocity.X() = item->WorldPose().Pos().X() > end ? -kBeltSpeed : 0;
        velocity.Y() = 0;
        link->SetLinearVel(velocity);
        link->SetAngularVel(ignition::math::Vector3d::Zero);
        if (item->WorldPose().Pos().X() > end) {
          link->AddForce(ignition::math::Vector3d(-0.35 * link->GetInertial()->Mass(), 0, 0));
        }
        if (item->WorldPose().Pos().X() <= end) {
          SetBeltFriction(iterator->first, 1.0);
          iterator = belt_items_.erase(iterator);
          continue;
        }
      }
      ++iterator;
    }
    auto robot = world_->ModelByName("open_manipulator_x");
    if (!robot) {
      return;
    }
    auto wrist = robot->GetLink("link5");
    auto left_joint = robot->GetJoint("gripper_left_joint");
    auto right_joint = robot->GetJoint("gripper_right_joint");
    if (!wrist || !left_joint || !right_joint) {
      return;
    }
    std::map<std::string, unsigned int> touched;
    auto manager = world_->Physics()->GetContactManager();
    for (unsigned int index = 0; index < manager->GetContactCount(); ++index) {
      auto contact = manager->GetContact(index);
      if (!contact || !contact->collision1 || !contact->collision2) {
        continue;
      }
      auto first = contact->collision1->GetLink();
      auto second = contact->collision2->GetLink();
      if (!first || !second || !first->GetModel() || !second->GetModel()) {
        continue;
      }
      if (first->GetModel() != robot && second->GetModel() == robot) {
        std::swap(first, second);
      }
      if (first->GetModel() != robot || second->GetModel() == robot) {
        continue;
      }
      const auto other = second->GetModel()->GetName();
      const auto name = first->GetName();
      if (other.rfind("item_", 0) == 0 && name == "gripper_left_link") {
        touched[other] |= 1;
      } else if (other.rfind("item_", 0) == 0 && name == "gripper_right_link") {
        touched[other] |= 2;
      } else if (name != "link1" && world_->SimTime().Double() - last_warning_ > 0.5) {
        std_msgs::msg::String message;
        message.data = name + " / " + other;
        contacts_->publish(message);
        last_warning_ = world_->SimTime().Double();
      }
    }
    if (grasp_joint_ || left_joint->Position(0) > 0.008 || right_joint->Position(0) > 0.008) {
      return;
    }
    for (const auto &entry : touched) {
      if (entry.second != 3) {
        continue;
      }
      auto item = world_->ModelByName(entry.first);
      if (!item || item->GetLinks().empty()) {
        continue;
      }
      auto link = item->GetLinks().front();
      const auto local = wrist->WorldPose().Inverse() * link->WorldPose();
      if (std::abs(local.Pos().X() - 0.132) > 0.025 ||
        std::abs(local.Pos().Y()) > 0.015 || std::abs(local.Pos().Z()) > 0.02) {
        continue;
      }
      grasp_joint_ = world_->Physics()->CreateJoint("fixed", robot);
      grasp_joint_->SetName("grasp_" + entry.first);
      grasp_joint_->Load(wrist, link, ignition::math::Pose3d::Zero);
      grasp_joint_->Init();
      held_link_ = link;
      held_link_->SetGravityMode(false);
      belt_items_.erase(entry.first);
      PublishState(entry.first);
      RCLCPP_INFO(node_->get_logger(), "Two-finger contact: attached %s", entry.first.c_str());
      break;
    }
  }

  void SetRunning(bool running)
  {
    belt_running_ = running;
    for (const auto &entry : belt_items_) {
      SetBeltFriction(entry.first, running ? 0.02 : 1.0);
    }
  }

  physics::WorldPtr world_;
  gazebo_ros::Node::SharedPtr node_;
  event::ConnectionPtr update_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr command_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr contacts_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr travel_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr belt_event_;
  physics::JointPtr grasp_joint_;
  physics::LinkPtr held_link_;
  std::mutex mutex_;
  std::deque<std::string> pending_commands_;
  std::map<std::string, bool> belt_items_;
  bool belt_running_ = false;
  // BÃ¡Â»â„¢ Ã„â€˜Ã¡ÂºÂ¿m quÃƒÂ£ng Ã„â€˜Ã†Â°Ã¡Â»Âng bÃ„Æ’ng (nhÃ†Â° encoder): cÃ¡Â»â„¢ng dÃ¡Â»â€œn tÃ¡Â»â€˜c Ã„â€˜Ã¡Â»â„¢ bÃ„Æ’ng x thÃ¡Â»Âi gian mÃƒÂ´ phÃ¡Â»Âng khi bÃ„Æ’ng chÃ¡ÂºÂ¡y.
  static constexpr double kBeltSpeed = 0.055;
  // Vi tri x ma vat dung lai tren bang chuyen.
  static constexpr double kStopX = 0.0;
  double travel_ = 0;
  double travel_target_ = 0;
  bool travel_mode_ = false;
  double last_sim_ = -1;
  double last_travel_publish_ = -1;
  double last_warning_ = 0;
};
GZ_REGISTER_WORLD_PLUGIN(ArmWorkcell)
}