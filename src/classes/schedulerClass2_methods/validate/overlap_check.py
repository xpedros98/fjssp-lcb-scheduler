import collections

def check_overlapping(intervals_dict):  # Finds overlaps, returning a list of pairs of overlapping intervals.
    nov_fb = collections.defaultdict(list)
    for node, intervals in intervals_dict.items():
        # Sort by start time
        intervals.sort(key=lambda x: x[0])

        # Compare consecutive intervals
        for i in range(len(intervals) - 1):
            s1, e1 = intervals[i]
            s2, e2 = intervals[i + 1]

            if s2 < e1:
                nov_fb[node].append(((s1, e1), (s2, e2)))

    return nov_fb