"""프레임 간 위치 이력을 캐시해서 velocity(속도)를 계산하는 상태 저장소.

사용 패턴:
    state = TrackingState()
    # 매 프레임 객체별 호출
    vel = state.update(key="cam1_Worker1", x=0.35, y=0.48, t=1.2)
    # vel = (vx, vy) 또는 None (첫 관측 / stale 재등장)

엣지 케이스:
  · 첫 관측 → 이전 데이터 없음 → None
  · 1초 이상 미관측 후 재등장 → stale → 이력 폐기 후 None (다음 프레임부터 다시)
  · 같은 프레임 두 번 호출(dt=0) → None (0 division 회피)

namespace 주의:
  · YOLO tracker 는 모델 호출 당 독립적으로 track_id 를 할당하므로
    cam1_track_1 과 cam2_track_1 이 같은 사람이라는 보장 없음.
  · 따라서 외부에서 `f"{cam_id}_{entity_id_or_track_id}"` 형태로 키를 만들어 넘길 것.
"""

from typing import Optional


class TrackingState:
    def __init__(self, stale_threshold_sec: float = 1.0):
        """
        Args:
            stale_threshold_sec: 이 시간보다 더 오래 끊긴 track 은 신뢰 불가로 간주.
                재등장 시 velocity 반환 대신 None (초기화하고 다음 프레임부터 계산).
        """
        # key → (world_x, world_y, timestamp_sec)
        self._last: dict[str, tuple[float, float, float]] = {}
        self._stale_threshold = stale_threshold_sec

    def update(
        self,
        key: str,
        world_x: float,
        world_y: float,
        timestamp: float,
    ) -> Optional[tuple[float, float]]:
        """현재 위치 기록 + 직전 관측과 비교한 velocity 반환.

        Args:
            key: 객체 고유 키 (예: "cam1_Worker1", "cam1_forklift_3")
            world_x, world_y: 월드 좌표 [m]
            timestamp: 관측 시각 [초] (time.time() 등 단조 증가 실수)

        Returns:
            (vx, vy) m/s 혹은 None.
            None 사유: 첫 관측, stale 재등장, dt<=0.
        """
        prev = self._last.get(key)
        self._last[key] = (world_x, world_y, timestamp)

        if prev is None:
            return None

        prev_x, prev_y, prev_ts = prev
        dt = timestamp - prev_ts
        if dt <= 0:
            return None  # 같은 프레임 중복 or 시간 역행
        if dt > self._stale_threshold:
            return None  # 너무 오래 끊김 → 이력 초기화 됐다고 간주

        vx = (world_x - prev_x) / dt
        vy = (world_y - prev_y) / dt
        return (vx, vy)

    def drop(self, key: str) -> None:
        """특정 키의 이력 제거 (객체가 영구히 사라진 경우)."""
        self._last.pop(key, None)

    def cleanup_stale(self, now_ts: float, max_age_sec: float = 10.0) -> int:
        """오래된 엔트리를 싹 청소 (장기 운용 시 메모리 누수 방지).

        Returns: 제거한 엔트리 개수.
        """
        expired = [
            k for k, (_, _, ts) in self._last.items()
            if now_ts - ts > max_age_sec
        ]
        for k in expired:
            del self._last[k]
        return len(expired)
