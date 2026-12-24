"""Find exact token recurrence independently of cache and transfer evidence."""


class History:
    """Index earlier token windows in one ordered request stream."""

    def __init__(self, minimum):
        self.minimum = minimum
        self.requests = {}
        self.windows = {}

    def compare(self, identity, tokens):
        prefix = 0
        for earlier in self.requests.values():
            limit = min(len(tokens), len(earlier))
            count = 0
            while count < limit and tokens[count] == earlier[count]:
                count += 1
            prefix = max(prefix, count)

        covered = set()
        shifted = set()
        spans = []
        ends = {}
        for start in range(prefix, len(tokens) - self.minimum + 1):
            window = tokens[start:start + self.minimum]
            for source, offset in self.windows.get(window, ()):
                diagonal = (source, offset - start)
                end = ends.get(diagonal, 0)
                if end >= start + self.minimum:
                    continue
                earlier = self.requests[source]
                end = start + self.minimum
                while end < len(tokens) and offset + end - start < len(earlier):
                    if tokens[end] != earlier[offset + end - start]:
                        break
                    end += 1
                ends[diagonal] = end
                covered.update(range(start, end))
                if offset != start:
                    shifted.update(range(start, end))
                spans.append({
                    "source_req": source,
                    "source_span": [offset, offset + end - start],
                    "target_span": [start, end],
                    "shifted": offset != start,
                })

        self.requests[identity] = tokens
        for start in range(len(tokens) - self.minimum + 1):
            window = tokens[start:start + self.minimum]
            self.windows.setdefault(window, []).append((identity, start))
        return {
            "prompt_tokens": len(tokens),
            "longest_earlier_prefix": prefix,
            "eligible_suffix_tokens": len(tokens) - prefix,
            "repeated_suffix_tokens": len(covered),
            "shifted_suffix_tokens": len(shifted),
            "spans": spans,
        }
