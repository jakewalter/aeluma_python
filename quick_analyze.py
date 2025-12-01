import numpy as np
from pyproj import Geod

data = np.load('20210309/detectv_compare_20210309_flag5_old.npz')
detectv = data['detectv']
indtri = data['indtri']
stalats = data['stalats']
stalons = data['stalons']

print(f"\nOLD TRIAD QUALITY ANALYSIS")
print("=" * 110)
print(f"{'ID':<4} {'Row':<15} {'Cnt':>5} {'XC_mean':>8} {'XC_med':>8} {'Vel_mean':>9} {'Vel_med':>9} {'Area_km2':>10} {'Degen':>7} {'Invalid':>8}")
print("=" * 110)

geod = Geod(ellps='WGS84')
triad_ids = detectv[0, :].astype(int)

for tid in np.unique(triad_ids):
    mask = triad_ids == tid
    count = mask.sum()
    row = indtri[tid]
    
    # Quality checks
    degenerate = len(set(row)) < 3
    invalid_idx = np.any(row < 0) or np.any(row >= len(stalats))
    
    # Calculate area
    area_km2 = 0.0
    if not invalid_idx and not degenerate:
        try:
            lats = [stalats[i] for i in row]
            lons = [stalons[i] for i in row]
            area, _ = geod.polygon_area_perimeter(lons, lats)
            area_km2 = abs(area) / 1e6
        except:
            pass
    
    # Statistics
    xc = detectv[1, mask]
    vel = detectv[2, mask]
    
    print(f"{tid:<4} {str(row):<15} {count:>5} {np.mean(xc):>8.3f} {np.median(xc):>8.3f} {np.mean(vel):>9.1f} {np.median(vel):>9.1f} {area_km2:>10.1f} {'YES' if degenerate else 'NO':>7} {'YES' if invalid_idx else 'NO':>8}")

print("=" * 110)

# Now compare to current
cur = np.load('20210309/detectv_compare_20210309_flag5_current.npz')
cur_ids = np.unique(cur['detectv'][0, :].astype(int))
old_ids = np.unique(triad_ids)
removed_ids = set(old_ids) - set(cur_ids)

print(f"\nSUMMARY:")
print(f"  Old triads: {len(old_ids)}")
print(f"  Current triads: {len(cur_ids)}")
print(f"  Removed triads: {sorted(removed_ids)}")
print(f"  Total old detections: {len(triad_ids)}")
print(f"  Total current detections: {cur['detectv'].shape[1]}")
print(f"  Detections removed: {len(triad_ids) - cur['detectv'].shape[1]}")
