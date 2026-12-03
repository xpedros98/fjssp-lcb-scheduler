# def first_available_line_start(self, line_start, intervals, d):
#     if 1 < len(intervals):
#         if line_start < intervals[0][0]-d:
#             return line_start
#         else:
#             for i, interval in enumerate(intervals):
#                 if i+1 < len(intervals):
#                     if d < intervals[i+1][0] - interval[1] and line_start < interval[1]:
#                         return interval[1]
#             if line_start < interval[1]:
#                 return interval[1]  # Last available ti.
#     else:
#         if line_start < intervals[0][0]-d:
#             return line_start
#         elif line_start < intervals[0][1]:
#             return intervals[0][1]
#     return line_start
def first_available_line_start(self, min_start, intervals, d):
    t = min_start
    for start, end in intervals:
        if t + d <= start:  # Task fits before any interval.
            return t
        if t >= end:  # Task may fit between the current intervals.
            continue

        # Try with next available time after the interval.
        t = end
    return t
