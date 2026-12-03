import pandas as pd

from src.classes.schedulerClass2_methods.validate.first_available_line_start import first_available_line_start


def add_remove_task(self, tasks, task_id, store_indx, diff, line_start,
                    order_id, product, path_id, phase_indx, d=1, overflow='allow'):
    """Append one REM (remove) task on the shared removing line ``self.remove_node``.

    All removal tasks live on the single ``self.remove_node`` resource, so two of them
    must never occupy the same slot. This helper shifts ``line_start`` forward past any
    REM task already present in ``tasks`` (via ``first_available_line_start``) before
    placing the new one, which is the single guarantee against NOV overlaps on the line.

    ``overflow`` selects what happens when the (shifted) end runs past ``self.timespan``:
      - ``'skip'``  : add nothing and return ``(tasks, None, None)`` so the caller skips.
      - ``'allow'`` : keep the task at its slot past the horizon (HIH/AHA builders and Ts drains;
                      losing the residue is worse). simulate_store sizes its arrays to the latest
                      end and the CP builder extends the horizon to hold committed tasks.
    (A former ``'clamp'`` mode pulled the end back to the horizon; since it only triggered when
    start >= timespan, it always produced a zero- or negative-length task.)

    Returns ``(tasks, line_start, line_end)`` with the actually placed slot, or
    ``(tasks, None, None)`` when skipped.
    """
    # Shift past any existing remove tasks on self.remove_node to avoid overlap.
    remove_intervals = [(t['start'], t['end'])
                        for _, t in tasks[tasks['node'] == self.remove_node].sort_values('start').iterrows()
                        if t['start'] < t['end']]
    if remove_intervals:
        line_start = first_available_line_start(self, line_start, remove_intervals, d)
    line_end = line_start + d

    overflow_hit = self.timespan <= line_end
    if overflow_hit:
        if overflow == 'skip':
            self.warn(f"cannot remove {diff} from S{store_indx} at k c [{line_end}, {self.timespan}]")
            return tasks, None, None
        else:  # 'allow'
            self.warn(f"residue {diff} from S{store_indx} removed past the horizon at k={line_start} (timespan {self.timespan}).")

    self.stores[store_indx].out_tasks.append(task_id)  # Register as buffer consumer so simulate_store sees the drain.
    removing_task = pd.DataFrame({'node': self.remove_node, 'og_line': None, 'process': self.remove_process,
                                  'order_id': order_id, 'product': product, 'path_id': path_id,
                                  'phase_indx': phase_indx, 'start': line_start, 'end': line_end, 'duration': d,
                                  'speed': diff, 'quantity': diff, 'in_store': store_indx, 'out_store': None,
                                  'bool': None, 'int': None}, index=[task_id])
    tasks = pd.concat([tasks, removing_task])
    return tasks, line_start, line_end
