from dataclasses import dataclass
from math import ceil
from typing import Optional, Tuple

@dataclass(frozen=True)
class Modulation:
    name: str
    reach_km: float
    bitrate_per_3slots_gbps: float

class ModulationTable:
    """
    Zgodnie z wymaganiami projektu:
    - 4 modulacje: BPSK/QPSK/16QAM/32QAM
    - Max bitrate na 3 sloty: 50/100/150/200 Gb/s
    - Max zasięg [km]: 6300/3500/1200/600
    Liczba slotów = ceil(bitrate / bitrate_per_3slots) * 3
    """
    def __init__(self) -> None:
        self.rows = [
            Modulation("BPSK",  6300.0,  50.0),
            Modulation("QPSK",  3500.0, 100.0),
            Modulation("16QAM", 1200.0, 150.0),
            Modulation("32QAM",  600.0, 200.0),
        ]
        self._by_eff = sorted(self.rows, key=lambda m: m.bitrate_per_3slots_gbps, reverse=True)

    def choose_for_distance(self, path_length_km: float) -> Optional[Modulation]:
        """Najbardziej wydajna modulacja, która obsłuży daną długość ścieżki."""
        for m in self._by_eff:
            if path_length_km <= m.reach_km:
                return m
        return None

    def slots_needed(self, bitrate_gbps: float, path_length_km: float) -> Tuple[int, Modulation]:
        """
        Zwraca (liczba_slotów, wybrana_modulacja).
        Liczba slotów = ceil(bitrate / bitrate_per_3slots) * 3
        """
        m = self.choose_for_distance(path_length_km)
        if m is None:
            raise ValueError(f"Żadna modulacja nie obsługuje ścieżki o długości {path_length_km} km.")
        if bitrate_gbps <= 0:
            return 0, m
        chunks = ceil(bitrate_gbps / m.bitrate_per_3slots_gbps)
        return chunks * 3, m

    def slots_required(self, bitrate_gbps: float, path_length_km: float) -> int:
        """
        Alias zgodny ze starym API: zwraca wyłącznie liczbę slotów.
        """
        slots, _ = self.slots_needed(bitrate_gbps, path_length_km)
        return slots
