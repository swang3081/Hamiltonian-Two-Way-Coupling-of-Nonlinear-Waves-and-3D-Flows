import sys

sys.path.append("./")

from expio import Exporter

# overide __init__, export_data, substep, get_dt


class BaseSim:
    def __init__(self, args):
        self._name = "[BASESIM]"
        self._t = 0.0
        self._vdt = 1 / 30
        self._total_frame = 100

    def get_dt(self):
        return self._vdt

    def export_data(self, frame):
        pass

    def export_data_base(self, frame):
        Exporter.flush()
        self.export_data(frame)
        Exporter.log_time_info()
        Exporter.tag_frame(frame)

    def run(self):
        for i in range(1, self._total_frame + 1):
            target_t = self._vdt * i
            while self._t < target_t:
                dt = self.get_dt()
                if self._t + dt >= target_t:
                    dt = target_t - self._t
                elif (self._t + dt * 2) >= target_t:
                    dt = (target_t - self._t) * 0.5

                Exporter.log(f"{self._name} substep [{(self._vdt / dt):.2f}]")
                Exporter.tick("substep")
                self.substep(dt)
                self._t += dt
                Exporter.tock("substep", 2)

            self.export_data_base(i)
        Exporter.log(f"{self._name} done")

    def substep(self, dt):
        pass


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", type=int, default=0, help="case")
    args = parser.parse_args()

    Exporter.init("exps", f"basetest")

    # Exporter.set_sync_func(wp.synchronize)

    solver = BaseSim(args)
    solver.run()
