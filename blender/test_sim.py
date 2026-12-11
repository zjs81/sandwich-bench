import sys, time, numpy as np
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'pylibs')); sys.path.insert(0, HERE)
from sim_core import Sim
s = Sim()
print('home', np.round(s.home, 3), 'grasp', np.round(s.grasp_pos(), 3))
s.start_demo()
t0 = time.time(); last = None
for k in range(int(30 / (1/60))):
    s.step(1/60)
    if k % 120 == 0:
        st = (s.task['phase'], s.task.get('idx'), s.held_cube())
        print(f"t={s.time:5.1f} {st} cubes z:", [round(s.cube_pos(i)[2], 3) for i in range(3)], 'grasp', np.round(s.grasp_pos(), 3))
print('wall', round(time.time() - t0, 1), 's for 60 s sim')
