f = open('flask_inference.py', 'r').read()

# Fix 1: min_hits
old1 = 'tracker = Sort(max_age=1, min_hits=3, iou_threshold=0.3)'
new1 = 'tracker = Sort(max_age=2, min_hits=1, iou_threshold=0.3)'
if old1 in f:
    f = f.replace(old1, new1)
    print('Fixed: min_hits')
else:
    print('min_hits already fixed or not found')

# Fix 2: occupy_counter reset
old2 = '                occupy_counter[idx]  = 0\n                if release_counter[idx] >= RELEASE_FRAMES:\n                    stable_occupied.discard(idx)'
new2 = '                if release_counter[idx] >= RELEASE_FRAMES:\n                    occupy_counter[idx] = 0\n                    stable_occupied.discard(idx)'
if old2 in f:
    f = f.replace(old2, new2)
    print('Fixed: occupy_counter')
else:
    print('occupy_counter already fixed or not found')

open('flask_inference.py', 'w').write(f)
print('Done')