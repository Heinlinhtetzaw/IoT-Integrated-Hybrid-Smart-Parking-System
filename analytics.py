from datetime import datetime

try:
    from .detection import slot_id
except ImportError:
    from detection import slot_id


class ParkingAnalytics:
    def __init__(self, smoothing_frames=3, event_limit=100):
        self.smoothing_frames = max(1, int(smoothing_frames))
        self.event_limit = max(1, int(event_limit))
        self.slot_status = {}
        self.candidate_status = {}
        self.candidate_counts = {}
        self.occupied_since = {}
        self.usage_counts = {}
        self.events = []

    def reset_slots(self, slots):
        valid_ids = [slot_id(slot, index) for index, slot in enumerate(slots)]
        valid_set = set(valid_ids)
        self.slot_status = {key: self.slot_status.get(key, False) for key in valid_ids}
        self.candidate_status = {
            key: value for key, value in self.candidate_status.items() if key in valid_set
        }
        self.candidate_counts = {
            key: value for key, value in self.candidate_counts.items() if key in valid_set
        }
        self.occupied_since = {
            key: value for key, value in self.occupied_since.items() if key in valid_set
        }
        self.usage_counts = {key: self.usage_counts.get(key, 0) for key in valid_ids}

    def process(self, raw_results):
        now = datetime.now()
        stable_results = []

        for result in raw_results:
            current_id = result["slot_id"]
            raw_status = bool(result["occupied"])
            stable_status = self.slot_status.get(current_id, False)

            if raw_status == stable_status:
                self.candidate_status[current_id] = raw_status
                self.candidate_counts[current_id] = 0
            else:
                if self.candidate_status.get(current_id) == raw_status:
                    self.candidate_counts[current_id] = self.candidate_counts.get(current_id, 0) + 1
                else:
                    self.candidate_status[current_id] = raw_status
                    self.candidate_counts[current_id] = 1

                if self.candidate_counts[current_id] >= self.smoothing_frames:
                    stable_status = raw_status
                    self.slot_status[current_id] = stable_status
                    self.candidate_counts[current_id] = 0
                    self._record_transition(now, current_id, stable_status)

            self.slot_status.setdefault(current_id, stable_status)
            stable_result = dict(result)
            stable_result["raw_occupied"] = raw_status
            stable_result["occupied"] = self.slot_status[current_id]
            stable_result["stabilizing"] = raw_status != self.slot_status[current_id]
            stable_results.append(stable_result)

        return stable_results

    def snapshot(self, slots):
        return [{
            "slot_id": slot_id(slot, index),
            "slot": slot,
            "occupied": self.slot_status.get(slot_id(slot, index), False),
            "raw_occupied": self.slot_status.get(slot_id(slot, index), False),
            "stabilizing": False,
            "score": 0,
            "label": "no frame",
        } for index, slot in enumerate(slots)]

    def _record_transition(self, timestamp, current_id, occupied):
        if occupied:
            self.occupied_since[current_id] = timestamp
            self.usage_counts[current_id] = self.usage_counts.get(current_id, 0) + 1
            message = f"Vehicle entered {current_id}"
        else:
            self.occupied_since.pop(current_id, None)
            message = f"Vehicle left {current_id}"
        self.add_event(timestamp, message)

    def add_event(self, timestamp, message):
        self.events.append(f"{timestamp.strftime('%H:%M:%S')}  {message}")
        self.events = self.events[-self.event_limit:]
        print(self.events[-1])

    def duration_label(self, current_id):
        start_time = self.occupied_since.get(current_id)
        if start_time is None:
            return "00:00"
        total_seconds = int((datetime.now() - start_time).total_seconds())
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def heat_ratio(self, current_id):
        maximum = max(self.usage_counts.values(), default=0)
        if maximum == 0:
            return 0.0
        return self.usage_counts.get(current_id, 0) / maximum
