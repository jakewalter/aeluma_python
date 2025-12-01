import numpy as np

def flagStragglers(trilat, trilon, ttsig, iii, mincluster, celermin):
    slats = trilat[iii]
    slons = trilon[iii]
    sigtimes = ttsig[iii]

    flag2 = np.ones(len(slats))  # flag for groups < mincluster
    ndet = len(slats)

    for jf in range(ndet):
        # for each detection, find distance to all other detections
        latdist = (slats[jf] - slats) * 111.11
        londist = (slons[jf] - slons) * np.cos(np.radians(slats[jf])) * 111.11
        rdist = np.sqrt(latdist**2 + londist**2)  # km
        rdist = rdist.flatten()
        
        # find tmax = max allowable time
        tmax = np.max(rdist) / celermin
        
        # find arrival time differences
        timediff = np.abs(sigtimes[jf] - sigtimes)
        timediff = timediff.flatten()
        
        ind = np.where((timediff < tmax) & (rdist > 0))[0]
        
        # are there mincluster detections within max allowable time?
        if len(ind) > mincluster:
            flag2[jf] = 0  # this point belongs to a large enough group

    ind = np.where(flag2 == 1)[0]  # subset of iii that are isolated
    iloner = iii[ind]  # eliminate these before next round
    
    return iloner
