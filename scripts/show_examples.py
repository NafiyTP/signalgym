"""Print one example per task and level.

    python scripts/show_examples.py [task_name]
"""

import sys

import signalgym as sg

names = sys.argv[1:] or sorted(sg.TASKS)
for name in names:
    for lvl in range(sg.get_task(name).num_levels):
        p = sg.create_dataset(name, 1, seed=0, level=lvl)[0]
        print(f"\n{'=' * 25} {name}  level {lvl} {'=' * 25}\n{p.question}\n--> {p.answer}")
