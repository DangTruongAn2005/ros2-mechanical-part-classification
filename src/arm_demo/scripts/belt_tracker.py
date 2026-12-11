"""Gán ID cho vật trên băng tải và đổi toạ độ camera sang vị trí gắp của robot.

Không phụ thuộc ROS/Gazebo để có thể kiểm thử riêng.

Ý tưởng:
* ID do camera tự cấp (1, 2, 3, ...) theo thứ tự vật xuất hiện trong buồng camera, không dùng
  tên model Gazebo. Băng chỉ chạy theo x nên thứ tự xuất hiện = thứ tự x tăng dần.
* Mỗi khung camera cho (x, y) của các vật trong buồng camera. Vật đã có ID được khớp theo
  vị trí dự đoán (x0 - quãng đường băng); vật mới xuất hiện ở phía sau nhận ID kế tiếp.
* Mỗi vật lưu x0 = x_camera + quãng_đường_băng_lúc_chụp, là vị trí khi bộ đếm băng = 0.
  Vị trí hiện tại luôn là x0 - quãng_đường_băng_hiện_tại, nên vẫn biết vị trí sau khi vật
  rời khỏi buồng camera. y không đổi vì băng chỉ chạy theo x.
"""
import math
from statistics import median


class EncoderHistory:
    """Lịch sử (thời gian, quãng đường băng) để lấy quãng đường tại thời điểm chụp ảnh."""

    def __init__(self, keep=500):
        self.keep = keep
        self.times = []
        self.values = []

    @property
    def ready(self):
        return bool(self.times)

    @property
    def latest(self):
        return self.values[-1] if self.values else None

    def add(self, time, value):
        if self.times and time < self.times[-1]:
            return
        self.times.append(time)
        self.values.append(value)
        if len(self.times) > self.keep:
            del self.times[:len(self.times) - self.keep]
            del self.values[:len(self.values) - self.keep]

    def at(self, time):
        if not self.times:
            return None
        if time <= self.times[0]:
            return self.values[0]
        if time >= self.times[-1]:
            return self.values[-1]
        low, high = 0, len(self.times) - 1
        while high - low > 1:
            middle = (low + high) // 2
            if self.times[middle] <= time:
                low = middle
            else:
                high = middle
        span = self.times[high] - self.times[low]
        if span <= 0:
            return self.values[low]
        fraction = (time - self.times[low]) / span
        return self.values[low] + (self.values[high] - self.values[low]) * fraction


class Track:
    def __init__(self, name, window=15):
        self.name = name
        self.window = window
        self.x0 = []
        self.y = []
        self.done = False

    @property
    def seen(self):
        return bool(self.x0)

    def add(self, x0, y):
        self.x0.append(x0)
        self.y.append(y)
        del self.x0[:-self.window]
        del self.y[:-self.window]

    def origin_x(self):
        return median(self.x0)

    def lateral(self):
        return median(self.y)


class BeltTracker:
    def __init__(self, capacity=5, gate=0.025, new_gap=0.035, confirm=2, max_age=6):
        self.capacity = capacity  # số vật tối đa camera được phép cấp ID trong một đợt
        self.order = []           # các ID camera theo thứ tự cấp: 1, 2, 3, ...
        self.tracks = {}
        self.gate = gate          # ngưỡng khớp vật đã có ID với vị trí dự đoán
        self.new_gap = new_gap    # vật mới phải cách mọi vị trí dự đoán ít nhất ngần này
        self.confirm = confirm    # số lần thấy để xác nhận vật mới
        self.max_age = max_age    # số khung được phép bỏ sót khi đang chờ xác nhận
        self.pending = []

    def id_for(self, index):
        """ID camera được cấp thứ index (0 = vật xuất hiện đầu tiên), hoặc None nếu chưa có."""
        return self.order[index] if 0 <= index < len(self.order) else None

    def estimate(self, name, encoder):
        """(x, y) hiện tại của vật trong toạ độ world, hoặc None nếu chưa thấy lần nào."""
        track = self.tracks.get(name)
        if track is None or not track.seen or encoder is None:
            return None
        return track.origin_x() - encoder, track.lateral()

    def pick_encoder(self, name, pick_x):
        """Giá trị bộ đếm băng tại đó vật tới x = pick_x."""
        track = self.tracks.get(name)
        if track is None or not track.seen:
            return None
        return track.origin_x() - pick_x

    def finish(self, name):
        if name in self.tracks:
            self.tracks[name].done = True

    def update(self, objects, encoder):
        """Khớp các vật camera thấy với ID.

        objects: danh sách dict có 'world' = [x, y, ...].
        encoder: quãng đường băng tại thời điểm chụp ảnh.
        Trả về (matched, created): matched = {ID: vật}, created = [ID mới].
        """
        if encoder is None:
            return {}, []
        known = [name for name in self.order if not self.tracks[name].done]
        pairs = []
        for name in known:
            expected_x, expected_y = self.estimate(name, encoder)
            for index, item in enumerate(objects):
                distance = math.hypot(item['world'][0] - expected_x, item['world'][1] - expected_y)
                if distance <= self.gate:
                    pairs.append((distance, name, index))
        pairs.sort()
        matched, used = {}, set()
        for _, name, index in pairs:
            if name in matched or index in used:
                continue
            matched[name] = objects[index]
            used.add(index)
        created = []
        predictions = [self.estimate(name, encoder) for name in known]
        limit = max((position[0] for position in predictions), default=-math.inf)
        for entry in self.pending:
            entry['age'] += 1
            entry['object'] = None
        for index in sorted((i for i in range(len(objects)) if i not in used),
                            key=lambda i: objects[i]['world'][0]):
            x, y = objects[index]['world'][0], objects[index]['world'][1]
            if x <= limit - 0.01:
                # vật mới luôn vào từ phía sau (x lớn hơn) vật cuối cùng đã biết; vật đứng trước thì bỏ qua
                continue
            if any(math.hypot(x - px, y - py) < self.new_gap for px, py in predictions):
                continue
            x0 = x + encoder
            for entry in self.pending:
                if entry['object'] is None and abs(entry['x0'] - x0) <= self.gate and abs(entry['y'] - y) <= self.gate:
                    entry.update(x0=x0, y=y, hits=entry['hits'] + 1, age=0, object=objects[index])
                    break
            else:
                self.pending.append({'x0': x0, 'y': y, 'hits': 1, 'age': 0, 'object': objects[index]})
        self.pending = [entry for entry in self.pending if entry['age'] <= self.max_age]
        self.pending.sort(key=lambda entry: entry['x0'])
        # ID cấp theo thứ tự x tăng dần: vật phía trước chưa đủ xác nhận thì giữ các vật phía sau.
        while self.pending and len(self.order) < self.capacity and self.pending[0]['hits'] >= self.confirm:
            entry = self.pending.pop(0)
            name = len(self.order) + 1
            self.order.append(name)
            self.tracks[name] = Track(name)
            self.tracks[name].add(entry['x0'], entry['y'])
            created.append(name)
            if entry['object'] is not None:
                matched[name] = entry['object']
        for name, item in matched.items():
            if name not in created:
                self.tracks[name].add(item['world'][0] + encoder, item['world'][1])
        return matched, created