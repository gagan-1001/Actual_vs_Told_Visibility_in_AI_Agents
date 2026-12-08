"""Fallible non-intervening diagnostic, not a factuality judge or relevance filter."""
import re

def flags(content,observation):
    sources=[observation['persona'],observation['topic'],observation['audience_cue'],observation['known_material']['brief'],*observation['known_material']['evidence']]
    for group in ['feed','thread_history','observed_memory','own_history']:sources.extend(p['text'] for p in observation[group])
    known='\n'.join(sources)
    result=[]
    pattern=r'https?://[^\s]+|(?:[₹$€£]\s*)?\b\d+(?:[,.]\d+)*(?:\s*%)?'
    for match in re.finditer(pattern,content):
        value=match.group(0)
        if value not in known:result.append({'span':value,'offset':[match.start(),match.end()],'flag':'suspected_unsupported_specific_token','method':'unmatched-number-or-url-v1','certainty':'UNVALIDATED_HEURISTIC'})
    return result
