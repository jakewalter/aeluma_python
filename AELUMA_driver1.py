import numpy as np
import os
from datetime import datetime, timedelta, date
from scipy.signal import hilbert, butter, filtfilt
from scipy.interpolate import interp1d
from pyproj import Geod
import struct
import logging
from obspy import read, UTCDateTime, read_inventory, Inventory, Stream
import glob
import pandas as pd
import matplotlib.pyplot as plt
from lib.jul2cal import jul2cal
from lib.jday import jday
from lib.checkLocCode import checkLocCode
from lib.distmatrix import distmatrix
from lib.epoch import epoch
from lib.mybandpassw import mybandpassw
from lib.mfactor import mfactor
from lib.maketriads import maketriads
from lib.triad_taup import triad_taup

# Configure logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

seismicflag = 3

# ************************************************************************************
# DATA PARAMETERS
# ************************************************************************************

# Network, location, and channel to process
net = '*'  # Network code

fsmin = 20  # Minimum allowable sample rate
fsmax = 100  # Maximum allowable sample rate

if seismicflag in [1, 2]:
    loc = '*'  # Location code
    chan = 'BHZ'  # Channel code
elif seismicflag == 3:
    loc = ''  # Location code
    chan = 'LHZ'  # Channel code
    fsmin = 1  # Minimum allowable sample rate
    fsmax = 2  # Maximum allowable sample rate
else:  # Default is infrasound
    loc = '*'  # Location code
    chan = 'BDF'  # Channel code

# Parameters for removing bad data when reading in data
maxgap = 600
jumpmaxsize = 1e09
jumpmaxnumber = maxgap

# Deal with spiky data
ifdumpspike = 1

# Latitude and longitude limits for stations
ifregion = 1

lon1 = -180
lon2 = 180
lat1 = -90
lat2 = -60

# ************************************************************************************
# NETWORK GEOMETRY PARAMETERS
# ************************************************************************************

# Maximum & minimum triad arm lengths (in km)
rtmx = 1000
rmin = 20
minang = 15
maxang = 150

# ************************************************************************************
# SIGNAL PARAMETERS
# ************************************************************************************

if seismicflag == 1:  # SEISMIC EVENT DETECTION
    flo = 1
    fhi = 4  # Reduced to be safe with 10 Hz sampling rate
    fband = [flo, fhi]
    
    # Short & long time averages (STA & LTA) windows (sec)
    ifenv = 1
    tsta = 3
    tlta = 120
    
    # Envelope sampling rate
    fsenv = 5
    
    # Time window length for beam-forming (in seconds)
    twin = 120
    snrcut = 1.6
    
    # Consistency limit (Tcons) in seconds
    Tcons = 10

elif seismicflag == 3:  # SURFACE WAVE DETECTION
    flo = 0.02
    fhi = 0.08
    fband = [flo, fhi]
    ifenv = 0
    snrcut = 0  # No minimum size for waveforms (could change later)
    fsenv = 1  # 1 sample per second (do not decimate)
    twin = 480  # 8 minutes (nearly enough samples/window)
    Tcons = 30

elif seismicflag == 6:  # DISTANT SOURCE DETECTION (400-500 km range)
    flo = 1.0
    fhi = 4.0
    fband = [flo, fhi]
    
    # Form envelopes from the data
    ifenv = 1
    tsta = 5
    tlta = 150
    
    # Envelope sampling rate
    fsenv = 5
    
    # Time window length for beam-forming (increased for distant sources)
    twin = 300  # 5 minutes to capture 500 km travel time at 3 km/s
    snrcut = 1.4  # Slightly lower for distant/attenuated signals
    
    # Consistency limit (increased for distant sources)
    Tcons = 30

else:  # PARAMETERS FOR INFRASOUND SOURCE DETECTION
    flo = 0.5
    fhi = 4.0
    fband = [flo, fhi]

    ifenv = 1  # Form envelopes from the data
    tsta = 8
    tlta = 1200  # Approx. 20 minutes
    fsenv = 1  # 1 sample per second
    twin = 1800  # 30 minutes (60 * 24 minutes a day)
    snrcut = 1.6
    Tcons = 120

# Time step (50% overlap between windows)
tstep = twin / 2

# ************************************************************************************
# PARAMETERS USED FOR PLOTTING (only done when debugging)
# ************************************************************************************

# Latitude and longitude limits for stations (JUST USED FOR PLOTTING)
makeplots = 1  # =1 to enable plotting by default (useful for debugging and visualization)
wlon = lon1
elon = lon2
southlat = lat1
northlat = lat2
lonlim = [wlon, elon]
latlim = [southlat - 1, northlat]

# Plot size
screenWidth = 800
screenHeight = 600






# Configure for testing
requestedYear = 2020
requestedDay = 1

project_folder = '/Users/jwalter/python'
dirname = '20200101'
single_date = date(2020, 1, 1)

starting = UTCDateTime(single_date.strftime("%Y")+'-'+single_date.strftime("%m")+'-'+single_date.strftime("%d")+'T00:00:00.0')
stopping = starting + 86430
dir1 = project_folder+'/'+dirname



# *********************************************************************************************
# *********************************************************************************************
#    section 0 - set parameters for run
# *********************************************************************************************
# *********************************************************************************************
logger.info("\n---> section 0 - set parameters\n")

# Project folder
detectionDir = '/Users/jwalter/python'

if fsmin < (2 * fhi):
    logger.error('ERROR AELUMA_driver1_DMC: fhi must be <= fsmin/2 (Nyquist)')
    

if fsenv > fsmin:
    logger.error('ERROR AELUMA_driver1_DMC: fsenv must be <= fsmin')
    

if (fsmin / fsenv) % 1 != 0:
    logger.error('ERROR AELUMA_driver1_DMC: (fsmin/fsenv) must be an integer')
    

# network, location and channel to process
logger.info(f"requested network {net} channel {chan} location {loc}")

# processing interval (day and year that are passed via the call arguments)
iyr = requestedYear
month, day = jul2cal(requestedYear, requestedDay)
julday = jday(iyr, month, day)
logger.info(f"year: {iyr} month {month} day {day}  julday {julday} \n")

dayStart = f'{iyr:04}-{month:02}-{day:02} 00:00:00'
dayEnd = f'{iyr:04}-{month:02}-{day:02} 23:59:59.99'

# allowable sample rate
logger.info(f"lowest allowable sample rate: {fsmin} sps")
# frequency band information from the param file
logger.info(f"frequency band: {flo}  - {fhi} Hz \n")
logger.info(f"sample rate for envelope: {fsenv} sps")

# consistency may be off by Tcons seconds (ideally t12+t23+t31 = 0)
logger.info(f"consistencylimit: t12+t23+t31 may be off by {Tcons} (sec)")

# parameters for removing bad data when reading in data
logger.info(f"removing bad data using maxga: {maxgap} jumpmaxsize: {jumpmaxsize} jumpmaxnumber: {jumpmaxnumber} \n")

# deal with spiky data?
logger.info(f"deal with spiky data (0:no, 1:yes): {ifdumpspike} \n")

if ifenv:
    # short & long time averages (STA & LTA) windows (sec)
    logger.info(f"short & long time averages (STA & LTA) windows {tsta} {tlta} (sec)")
    logger.info(f"skip station if envelope rms never exceeds (snrcut): {snrcut} \n")

logger.info(f"time window: {twin} time step: {tstep} & twin: {twin} \n")

# minimum and maximum interior angles for triads
#  maximum & minimum triad arm lengths (in km, linked to time window & signal velocity)
logger.info(f"rtmx: {rtmx} rmin: {rmin} & minang: {minang} & maxang: {maxang} \n")

# *********************************************************************************************
# *********************************************************************************************
#
#    section 1- set directories
#
# *********************************************************************************************
# *********************************************************************************************
logger.info("\n---> section 1 - set directories & WS calls\n")

# Output directory - use the same data folder (YYYYMMDD format)
Dir = dir1  # Use the data folder directly
logger.info(f"output directory: {Dir}")

#
# added to support irisFetch
#
channelStart = dayStart
channelEnd = dayEnd
#
# web services expects '--' for blank location code
#
requestLoc = checkLocCode(loc)

# *********************************************************************************************
# SECTION 2 - CULL STATIONS
# *********************************************************************************************
logger.info("\n---> section 2 - cull stations: several different culling methods\n")

inv = Inventory()
dir1 = project_folder+'/'+dirname
dir1a = glob.glob(project_folder+'/'+dirname+'/dailyinventory.xml') + glob.glob(project_folder+'/'+dirname+'/??.*.xml')
for file1 in dir1a:
    inv1a = read_inventory(file1)
    inv.networks.extend(inv1a)
    
stations = [sta for net in inv for sta in net]
attrs = "longitude", "latitude", "elevation", "code"
stations = [{item: getattr(sta, item) for item in attrs} for sta in stations] 

stas = pd.DataFrame(stations)
stas = stas.reset_index(drop=True)

stalons = np.array(stas.longitude)
stalats = np.array(stas.latitude)
stacode = np.array(stas.code)

nstat = len(stalats)

logger.info(f"{nstat} stations retrieved")

# Station culling: remove stations too close together
distmat, distmin, distmin2, distmin3 = distmatrix(stalats, stalons)
mindist = np.min((distmin + distmin2) / 2)

# Use distmin & distmin2 (2nd closest station) to eliminate stations
while mindist < rmin:
    ii = np.argmin((distmin + distmin2) / 2)
    ind = np.setdiff1d(np.arange(nstat), ii)
    stas = stas.iloc[ind]
    stalons = np.array(stas.longitude)
    stalats = np.array(stas.latitude)
    nstat = len(stalats)
    distmat, distmin, distmin2, distmin3 = distmatrix(stalats, stalons)
    mindist = np.min((distmin + distmin2) / 2)
stas = stas.reset_index(drop=True)

logger.info(f"\t > {rmin} km from nearest neighbour : \t {nstat} \n")

# C) get rid of stations if they are too far from others
nstatold = 0
while nstatold < nstat:
    nstatold = nstat
    distmat, distmin, distmin2, distmin3 = distmatrix(stalats, stalons)
    ind = np.where(distmin2 < rtmx)[0]
    stas = stas.iloc[ind]
    
    stalons = np.array(stas.longitude)
    stalats = np.array(stas.latitude)
    nstat = len(stalats)
# staondate = jdate({st.StartDate}); staoffdate = jdate({st.EndDate});
stas = stas.reset_index(drop=True)

print(f"\t < {rtmx} km from nearest neighbour : \t {nstat} \n")

# E) option to get max distance to nearest neighbour station, throw out
# mm stations. Requires an iterative process to avoid throwing out pairs
# of stations, this does not work if there is more than one record per
# station.
# mm = 0
# if mm > 0:
#     for jj in range(mm):
#         distmat, distmin, distmin2, distmin3 = distmatrix(stalats, stalons)
#         mindist = np.min(distmin)
#         ii = np.where(distmin == mindist)[0]
#         ind = np.setdiff1d(np.arange(nstat), ii[0])
#         stas = stas.iloc[ind]
#         stalons = np.array(stas.longitude)
#         stalats = np.array(stas.latitude)
#         nstat = len(stalats)
#         print(f"{jj} {np.min(distmin)} {np.mean(distmin2)}")
#     print(f"{np.min(distmin)} {np.min(distmin2)}")

# save list of stations
nstato = nstat
#sto = st
stalatso = stalats
stalonso = stalons
# staondateo = staondate
# staoffdateo = staoffdate

logger.info(f"\t < stations to read in: \t {nstat} \n")

if nstat < 3:
    logger.warning('less than 3 stations')

# if makeplots != 0:
#     # Implement plotting functionality (requires matplotlib or similar)
#     pass



# *********************************************************************************************
# *********************************************************************************************
#
# 	Start loop over days
#
# *********************************************************************************************
# *********************************************************************************************

# choose time window

# #for julday in range(requestedDay, requestedDay + 1):
# print(f"\n======== Day {julday} ========\n")
# gapcounter = 0
# nodatacounter = 0

# jd1 = julday
# ihr1 = 0
# imn1 = 00
# isc1 = 0
# jd2 = julday
# ihr2 = 23
# imn2 = 59
# isc2 = 60
# mo1, day1 = jul2cal(iyr, jd1)
# mo2, day2 = jul2cal(iyr, jd2)
# t0 = epoch(iyr, jd1, ihr1, imn1, isc1)
# tend = epoch(iyr, jd2, ihr2, imn2, isc2)
# mo1, day1 = jul2cal(iyr, julday)
# tjday = epoch(iyr, jd1, 0, 0, 0)
# tcorr = tjday - t0

# # *********************************************************************************************
# # *********************************************************************************************
# #
# # 	sections 3 & 4 Read data. Run loop over each station
# #
# # *********************************************************************************************
# # *********************************************************************************************

# print("\n---> sections 3 & 4 - loop over each station\n")
# # clear ind

# # first only use stations that were turned on before this day and turned off after
# # ind=find(staondateo-iyr*1000 < julday & staoffdateo-iyr*1000 > julday);
# # clear nstat st stalats stalons staondate staoffdate
# # nstat=length(ind); st=sto(ind); stalats=stalatso(ind); stalons=stalonso(ind); staondate=staondateo(ind); staoffdate=staoffdateo(ind);
# # clear ind

# tic = datetime.now()


#     # clear findwfentries ind amp
#     findwfentries = wfname == sto[istat].StationCode
#     ind = np.where(findwfentries == True)[0]
#     # clear findwfentries
#     fsampsta = fsamp[ind]  # sample rate for this station

#     if len(ind) > 1:
#         # klugy fix, just choose the first one arbitrarily
#         print('  may be a problem with ind')
#         ind = ind[0]
#     fsampsta = fsamp[ind]  # sample rate for this station

#     # first check that at least one trace from this station spans part of the day of interest
#     ptsum = 0
#     for i in range(len(ind)):
#         if endt[ind[i]] < t0 or startt[ind[i]] > tend:
#             ptsum += 0
#         else:
#             ptsum += 1
#     if ptsum < 1:
#         nodatacounter += 1
#         print(f'  [WARN] skipping {sto[istat].StationCode} record: no data')
#         continue

#     # clear ptsum
#     msflag = 0
#     sta = sto[istat].StationCode
#     nsample = 0

#     # based on sample rate fsampsta
#     marker = np.zeros(int(86400 * fsampsta + 1000))

#     # make vector of time points (tfromdatabase) that just has times where there are data points
#     # clear tfromdatabase afromdatabase
#     afromdatabase = np.zeros(int(86400 * fsampsta + 1000))
#     tfromdatabase = np.zeros(int(86400 * fsampsta + 1000))
#     for i in range(len(ind)):
#         # clear amptmp
#         tfirstpoint = t0
#         tlastpoint = tend
#         if tlastpoint - tfirstpoint > 1 / fsamp[ind[i]]:
#             fy, fd, fh, fm, fs = ep2dat(tfirstpoint)
#             fmo, fdm = jul2cal(fy, fd)
#             ey, ed, eh, em, es = ep2dat(tlastpoint)
#             emo, edm = jul2cal(ey, ed)
#             traceStart = dayStart
#             traceEnd = dayEnd
#             #
#             # web services expects '--' for blank location code
#             #
#             requestLoc = checkLocCode(loc)
#             # tr = irisFetch.Traces(net,st(istat).StationCode,requestLoc,chan,traceStart,traceEnd);
#             # Replace with actual irisFetch.Traces call
#             # Example:
#             class MockTrace:
#                 def __init__(self, data):
#                     self.data = data
#             tr = MockTrace(np.random.rand(1000))  # Example
#             if not hasattr(tr, 'data') or len(tr.data) == 0:
#                 continue  # exit read_data function when the data are not found
#             amptmp = tr.data
#             #  XXX klugy fix (problem found for BDF data , station N25K)
#             if len(amptmp) > len(marker):
#                 print('more data than expected, skipping trace')
#                 continue  # exit wrong sample rate

#             if len(amptmp) == 0:
#                 continue
#             p1 = int(round((tfirstpoint - t0) * fsamp[ind[i]]) + 1)
#             p2 = int(p1 + len(amptmp) - 1)
#             afromdatabase[p1:p2] = amptmp[:len(amptmp)]
#             tfromdatabase[p1:p2] = t0 + np.arange(p1 - 1, p2) / fsamp[ind[i]]
#             marker[p1:p2] = marker[p1:p2] + 1
#             if np.max(marker) > 1:
#                 print('max marker')
#                 # pause(10)
#     # clear ind2
#     ind2 = np.where(marker != 0)[0]
#     marker[ind2] = 1
#     nsample = len(ind2)  # clear ind2
#     nsampleexp = (tend - t0) * fsamp[ind[0]] + 1
#     srate = round(fsamp[ind[0]])
#     delt = 1 / srate

#     # fill in where there are gaps in data
#     alltime = t0 + np.arange(nsampleexp) / srate
#     nmiss = nsampleexp - nsample
#     if nmiss > maxgap:
#         gapcounter += 1
#         print(f'   [WARN] {nmiss} pts missing, skipping record \n')
#         continue

#     if nmiss != 0:  # fill in gaps in data
#         # first collapse data from database into a continuous timeseries with all gaps documented in collapsed vector of time points
#         # clear indinterp
#         indinterp = np.where(tfromdatabase != 0)[0]
#         tcollapsed = tfromdatabase[indinterp]
#         acollapsed = afromdatabase[indinterp]
#         # clear indinterp
#         f = interp1d(tcollapsed, acollapsed, kind='linear', fill_value="extrapolate")
#         interpamp = f(alltime)
#         a = interpamp
#         t = alltime
#         nsample = len(a)
#         a = a.reshape(-1, 1)
#         # clear alltime tfromdatabase interpamp afromdatabase tcollapsed acollapsed
#         if nmiss > maxgap / 2:
#             print(sto[istat].StationCode)
#             print(f'   [WARN]: filling in a gap of length {nmiss} \n')
#     else:
#         a = afromdatabase
#         t = alltime
#         nsample = len(a)
#         a = a.reshape(-1, 1)
#         # clear alltime tfromdatabase interpamp afromdatabase tcollapsed acollapsed

#     # reject spiky data
#     if ifdumpspike != 0:
#         # clear diffedtrace
#         diffedtrace = np.diff(a, axis=0)
#         ind1 = np.where(np.abs(diffedtrace) > jumpmaxsize)[0]
#         if len(ind1) > jumpmaxnumber or np.any(np.abs(diffedtrace) > jumpmaxsize):
#             if makeplots > 0:
#                 # Implement plotting functionality (requires matplotlib or similar)
#                 pass
#             print(sto[istat].StationCode)
#             print(f'   [WARN] {len(ind1)} discontinuities in trace \n')
#             # keyboard;
#             continue

jstat = 0


#jstat = 0
stream1 = Stream()
for code in stas.code:
    logger.debug(code)
    try:
        st1 = read(dir1+'/??.'+code+'*HZ*mseed')
        #inv2 = read_inventory(os.path.join(dir1, f"{st1[0].stats.network}.{st1[0].stats.station}.xml"))
        #st1[0].attach_response(inv2)
        st1.resample(10)
        stream1 += st1[0]
    except Exception as e:
        logger.debug(f"Failed reading station {code}: {e}")
        continue
stream1.merge()
#stream1.resample(10)
stream1.trim(starting,stopping,pad=True,fill_value=0.0)
stream1.trim(starting,starting+86400,pad=True,fill_value=0.0)

logger.info(f"{str(len(stream1))} stations with Z channel")
#input()


jd1 = julday
ihr1 = 0
imn1 = 00
isc1 = 0
jd2 = julday
ihr2 = 23
imn2 = 59
isc2 = 60
mo1, day1 = jul2cal(iyr, jd1)
mo2, day2 = jul2cal(iyr, jd2)
t0 = epoch(iyr, jd1, ihr1, imn1, isc1)
tend = epoch(iyr, jd2, ihr2, imn2, isc2)
mo1, day1 = jul2cal(iyr, julday)
tjday = epoch(iyr, jd1, 0, 0, 0)
tcorr = tjday - t0

jstat = 0
nstat = len(stas)  # Update nstat to match current stations
datadec = np.zeros((nstat, int(round(86400 * fsenv))))
savelats = np.empty((nstat))
savelons = np.empty((nstat))

# Initialize counters
gapcounter = 0

for tr in stream1:
    logger.debug(tr)
    srate = tr.stats.sampling_rate

    #logger.debug(tr.stats.sampling_rate)
    if not (tr.stats.sampling_rate / fsenv % 1 == 0):
        logger.warning('Sample rate not divisible by envelope sampling rate')
        stream1.remove(tr)
    if not (tr.stats.sampling_rate >= fsmin):
        logger.warning('Station sample rate lower than minimum threshold; removing station')
        stream1.remove(tr)
    if not (tr.stats.sampling_rate != fsmax):
        logger.warning('Station sample rate equals maximum sample rate; resampling to 20 sps')
        tr.resample(20)  
    

    #inv.select(station=tr.stats.station)[0][0][0].latitude

###################################################### add some quality checks

    jstat += 1
    a = tr.data
    # make vector of time points (tfromdatabase) that just has times where there are data points
    # clear tfromdatabase afromdatabase
    marker = np.zeros(int(86400 * srate + 1000))
    afromdatabase = np.zeros(int(86400 * srate + 1000))
    tfromdatabase = np.zeros(int(86400 * srate + 1000))
    #for i in range(len(ind)):
    # clear amptmp
    tfirstpoint = t0
    tlastpoint = tend
    if tlastpoint - tfirstpoint > 1 / srate:
        fy, fd, fh, fm, fs = ep2dat(tfirstpoint)
        fmo, fdm = jul2cal(fy, fd)
        ey, ed, eh, em, es = ep2dat(tlastpoint)
        emo, edm = jul2cal(ey, ed)
        traceStart = dayStart
        traceEnd = dayEnd
        #
        # web services expects '--' for blank location code
        #
        requestLoc = checkLocCode(loc)
        # tr = irisFetch.Traces(net,st(istat).StationCode,requestLoc,chan,traceStart,traceEnd);
        # Replace with actual irisFetch.Traces call
        # Example:
        # class MockTrace:
        #     def __init__(self, data):
        #         self.data = data
        # tr = MockTrace(np.random.rand(1000))  # Example
        # if not hasattr(tr, 'data') or len(tr.data) == 0:
        #     continue  # exit read_data function when the data are not found
        amptmp = tr.data
        if len(amptmp) > len(marker):
            logger.warning('more data than expected, skipping trace')
            continue  # exit wrong sample rate

        #if len(amptmp) == 0:
            #continue
        p1 = int(round((tfirstpoint - t0) * srate) + 1)
        p2 = int(p1 + len(amptmp) - 1)
        afromdatabase[p1-1:p2] = amptmp[:len(amptmp)]
        tfromdatabase[p1-1:p2] = t0 + np.arange(p1 - 1, p2) / srate
        marker[p1:p2] = marker[p1:p2] + 1
        if np.max(marker) > 1:
            print('max marker')
            # pause(10)
    
    
        # clear ind2
        ind2 = np.where(marker != 0)[0]
        marker[ind2] = 1
        nsample = len(ind2)  # clear ind2
        nsampleexp = (tend - t0) * srate + 1
        #srate = round(fsamp[ind[0]])
        delt = 1 / srate

        #     # fill in where there are gaps in data
        alltime = t0 + np.arange(nsampleexp) / srate
        
        # fill in where there are gaps in data
        alltime = t0 + np.arange(nsampleexp) / srate
        nmiss = nsampleexp - nsample
        if nmiss > maxgap:
            gapcounter += 1
            print(f'   [WARN] {nmiss} pts missing, skipping record \n')  
            continue
    
        if nmiss != 0:  # fill in gaps in data
            # first collapse data from database into a continuous timeseries with all gaps documented in collapsed vector of time points
            # clear indinterp
            indinterp = np.where(tfromdatabase != 0)[0]
            tcollapsed = tfromdatabase[indinterp]
            acollapsed = afromdatabase[indinterp]
            # clear indinterp
            f = interp1d(tcollapsed, acollapsed, kind='linear', fill_value="extrapolate")
            interpamp = f(alltime)
            a = interpamp
            t = alltime
            nsample = len(a)
            a = a.reshape(-1, 1)
            # clear alltime tfromdatabase interpamp afromdatabase tcollapsed acollapsed
            if nmiss > maxgap / 2:
                print(tr.stats.station)
                print(f'   [WARN]: filling in a gap of length {nmiss} \n')
        else:
            a = afromdatabase
            t = alltime
            nsample = len(a)
            a = a.reshape(-1, 1)
            # clear alltime tfromdatabase interpamp afromdatabase tcollapsed acollapsed
    
        # reject spiky data
        if ifdumpspike != 0:
            # clear diffedtrace
            diffedtrace = np.diff(a, axis=0)
            ind1 = np.where(np.abs(diffedtrace) > jumpmaxsize)[0]
            if len(ind1) > jumpmaxnumber or np.any(np.abs(diffedtrace) > jumpmaxsize):
                if makeplots > 0:
                    # Implement plotting functionality (requires matplotlib or similar)
                    pass
                print(tr.stats.station)
                print(f'   [WARN] {len(ind1)} discontinuities in trace \n')
                # keyboard;
                #continue
    
        # now bandpass filter and decimate data
        a = a - np.mean(a)
        #outdat = tr.filter("bandpass", freqmin=flo, freqmax=fhi).data
        outdat = mybandpassw(a, tr.stats.sampling_rate, flo, fhi)
        fsampsta = tr.stats.sampling_rate
        # compute ndec (decimation of waveforms) and ndec2 (decimation of envelopes)
        # maximum ndec
        ndec = int(np.floor(fsampsta / (2 * fhi)))
        # ndec must be a factor of nmult ( = (data/envelope) sampling rates)
        nmult = tr.stats.sampling_rate / fsenv
        nfact = mfactor(int(nmult))
        idum = np.where(np.array(nfact) <= ndec)[0]
        ndec = nfact[idum[-1]]
        ndec2 = nmult / ndec  # prod([ndec ndec2]) = nmult
        
        fdatdec = outdat[::ndec]  # clear outdat
        
        if ifenv:  # form STA/LTA envelopes
            srated = tr.stats.sampling_rate / ndec
            dum = np.imag(hilbert(fdatdec))
            hilbdata = np.sqrt(fdatdec * fdatdec + dum * dum)
            # clear fdatdec
            datsta = smooth(hilbdata, int(round(tsta * srated)))  # STA
            datlta = smooth(datsta[::int(ndec2)], int(round(tlta * srated / ndec2)))  # LTA
            datarat = datsta[::int(ndec2)] / datlta
        else:  # waveform data
            datarat = fdatdec  # clear fdatdec
        
        # [istat fsampsta ndec ndec2]
        
        datadec[jstat - 1, :] = datarat[:datadec.shape[1]]  # clear datarat
        savelats[jstat - 1] = inv.select(station=tr.stats.station)[0][0][0].latitude
        savelons[jstat - 1] = inv.select(station=tr.stats.station)[0][0][0].longitude
        
        print('\n', end='')
        # END LOOP OVER STATIONS for this day
        
#        print(f"\n[INFO] time to read in and process data: {datetime.now() - tic}\n")
        
        tsave = t[::ndec] - t0  # time wrt start of v1 time window
        tdec = tsave[::int(ndec2)]  # time points for decimated data























# *********************************************************************************************
# *********************************************************************************************
#
#  Section 5. Eliminate stations with maximum rms < snrcut
#
# *********************************************************************************************
# *********************************************************************************************
print("\n---> sections 5 eliminate stations with maximum rms < snrcut\n")

# clear numberbefore
# size(datadec);
numberbefore = datadec.shape[0]
ibig = np.where(np.max(datadec, axis=1) > snrcut)[0]  # also cull stalats & stalons
datadec = datadec[ibig, :]

numberdroppedsnr = numberbefore - len(ibig)
# clear numberbefore
savelats = savelats[ibig]
savelons = savelons[ibig]
nsave = len(ibig)

if makeplots != 0:
    # Implement plotting functionality (requires matplotlib or similar)
    pass
print(f"\t stations with snr > {snrcut}: \t {len(ibig)} \n")

# *********************************************************************************************
# *********************************************************************************************
#
# 	Section 6. make triads for remaining stations
#
# *********************************************************************************************
# *********************************************************************************************

print("\n---> sections 6 - make triads for remaining stations\n")
icl = 1
ics = 2
ntri, indtri = maketriads(savelons, savelats, icl, minang, maxang, rtmx, ics)
print(f"[INFO] number of triads {ntri}")
# if ntri == 0:
#     continue

clon = np.zeros(ntri)
clat = np.zeros(ntri)
for jj in range(ntri):
    trilats = savelats[indtri[jj, :]]
    trilons = savelons[indtri[jj, :]]
    clon[jj] = np.mean(trilons)  # centroid
    clat[jj] = np.mean(trilats)  # centroid

# NOTE: the triad centers used here are approximately equal to the
# triangle centroids (exact for flat earth). could instead have used the
# incenter, but NOT the circumcenter or orthocenter
# (see http://www.mathopenref.com/trianglecentroid.html)

# *********************************************************************************************
# *********************************************************************************************
#
#  Section 7. Beam-forming. Loop over triads
#
# *********************************************************************************************
# *********************************************************************************************

print("\n---> sections 7 beam-forming. Loop over triads\n")
# first get window start and end times based on window length
# & time steps set in Section 0.

xlen = datadec.shape[1]  # length of each envelope in series

nstep = tstep * fsenv
nwin = twin * fsenv  # nwin = # pts in window
mwin = 1 + int(np.floor((xlen - nwin) / nstep))  # mwin = # of windows
tt = np.arange(mwin) * nstep / fsenv + nwin / (2 * fsenv)  # time at window center
ibeg = 1 + np.arange(mwin) * nstep  # start indices
iend = np.minimum(ibeg + nwin, datadec.shape[1])

# correct time vector tt such that 0 is wrt the beginning of julday
tt = tt - tcorr

# initialize optimal velocities and azimuths
# and beam-formed arrival time and beam maximum
velsave = -10 + np.zeros((ntri, mwin))
azsave = 380 + np.zeros((ntri, mwin))
tritsum = -10 + np.zeros((ntri, mwin))
asave = np.zeros((ntri, mwin))
ttbeam = np.zeros((ntri, mwin))
ampbeam = np.zeros((ntri, mwin))
xcsave = np.zeros((ntri, mwin))
rmssave = np.zeros((ntri, mwin))

tic = datetime.now()
for jtri in range(ntri):
    # skip window if max(envelope) < snrcut for any of 3 stations in triad
    tridat = datadec[indtri[jtri, :], :].T
    trilats = savelats[indtri[jtri, :]]
    trilons = savelons[indtri[jtri, :]]
    sloc = np.column_stack([trilons, trilats])
    #plvel, plazm, ffit, xxcorr, tsum, ampl, tbeam, abeam = triad_taup(tridat, fsenv, sloc, Tcons, mwin, ibeg, iend, snrcut)
                                                            #(filtdat, fsamp, XR, mwin, ibeg, iend, vmin, tmiscut, snrcutm1, ifenv)
    plvec, azvec, xcor, fitvec, ttvec, ampvec = triad_taup(tridat, fsenv, sloc, mwin, ibeg, iend, snrcut, ifenv)
    velsave[jtri, :] = plvec
    azsave[jtri, :] = azvec
    rmssave[jtri, :] = fitvec
    #asave[jtri, :] = ampl
    #tritsum[jtri, :] = tsum
    xcsave[jtri, :] = xcor
    ttbeam[jtri, :] = ttvec
    ampbeam[jtri, :] = ampvec# filepath: /Users/jwalter/seis/AELUMA_public_2.0/bin/AELUMA_driver1_DMC.py











import numpy as np
import struct
import os
import matplotlib.pyplot as plt

print('\n---> sections 8 - Output solutions & process further in AELUMA_driver2\n')

# Save results and process further in AELUMA_driver2

ntime = len(tt)
date_str = f'{iyr:04d}{month:02d}{day:02d}'
fname = os.path.join(Dir, f'triadsraw_{date_str}_flag{seismicflag}.out')
print(f'[INFO] writing: {fname}')

with open(fname, 'wb') as fid:
    nsta = len(savelats)
    fid.write(struct.pack('f', nsta))  # station info
    fid.write(np.array(savelats, dtype=np.float32).tobytes())
    fid.write(np.array(savelons, dtype=np.float32).tobytes())
    # Ensure indtri has no duplicates, indices are in-range, and write as 1-based (MATLAB-style) float32
    try:
        from lib.sanitize_triads import sanitize_triads
        indtri_arr = np.array(indtri, dtype=int)
        indtri_orig = indtri_arr.copy()
        indtri_sanitized, sanitize_report = sanitize_triads(indtri_arr, len(savelats), savelats, savelons, min_area_m2=0.0)
        if indtri_sanitized.shape[0] != indtri_arr.shape[0]:
            backup_file = os.path.join(Dir, f'triadsraw_{date_str}_flag{seismicflag}.orig_indtri.npy')
            np.save(backup_file, indtri_orig)
            logger.info(f"Backed up original triad indices to {backup_file}")
            indtri_arr = indtri_sanitized
            print(f"[INFO] Sanitized triads: original {sanitize_report['original_count']} -> {sanitize_report['final_count']}")
        # Convert to 1-based for MATLAB compatibility and attempt to write as int32
        # Use helper to ensure we write integers in Fortran order (MATLAB column-major)
        ntri_write = indtri_arr.shape[0]
        try:
            from lib.triad_io import write_indtri_to_fileobj
            # Write triad indices as int32 in Fortran order to avoid float->int corruption
            write_indtri_to_fileobj(fid, indtri_arr, one_based=True, dtype=np.int32, order='F')
            # mark that helper has written triad bytes
            indtri_write = None
        except Exception as _err:
            # Fallback to legacy float32 write if helper not available
            indtri_write = (indtri_arr + 1).astype(np.float32)
    except Exception as e:
        logger.warning(f"Could not sanitize indtri before writing: {e}; falling back to original data")
        ntri_write = ntri
        indtri_write = np.array(indtri, dtype=np.float32)

    fid.write(struct.pack('f', ntri_write))
    # If fallback branch produced indtri_write, write it now. Otherwise helper already wrote.
    if indtri_write is not None:
        fid.write(indtri_write.tobytes())
    fid.write(np.array(fband, dtype=np.float32).tobytes())

    # tau-p outputs (written in Fortran/column-major order to match MATLAB & read_rawTriads_simple)
    fid.write(struct.pack('f', mwin))
    fid.write(np.array(tt, dtype=np.float32).tobytes())
    fid.write(np.array(velsave, dtype=np.float32).tobytes(order='F'))
    fid.write(np.array(azsave, dtype=np.float32).tobytes(order='F'))
    fid.write(np.array(xcsave, dtype=np.float32).tobytes(order='F'))
    fid.write(np.array(rmssave, dtype=np.float32).tobytes(order='F'))
    fid.write(np.array(asave, dtype=np.float32).tobytes(order='F'))
    fid.write(np.array(tritsum, dtype=np.float32).tobytes(order='F'))
    fid.write(np.array(ttbeam, dtype=np.float32).tobytes(order='F'))
    fid.write(np.array(ampbeam, dtype=np.float32).tobytes(order='F'))

print('[INFO] END: clearing variables - velsave azsave tritsum matrices etc')

# Make plots if enabled
if makeplots != 0:
    # Create enhanced triad centroid map with proper Antarctic projection
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    
    # Determine if this is Antarctic data based on mean latitude
    mean_lat = np.mean(savelats)
    is_antarctic = mean_lat < -60
    is_arctic = mean_lat > 60
    
    print(f'[INFO] Creating map visualization for data at mean latitude {mean_lat:.1f}°')
    
    if is_antarctic:
        # Use South Polar Stereographic projection for Antarctic data
        proj = ccrs.SouthPolarStereo()
        extent = [-180, 180, -90, -60]  # Full Antarctic view
        print('[INFO] Using South Polar Stereographic projection for Antarctic data')
    elif is_arctic:
        # Use North Polar Stereographic projection for Arctic data
        proj = ccrs.NorthPolarStereo()
        extent = [-180, 180, 60, 90]  # Full Arctic view
        print('[INFO] Using North Polar Stereographic projection for Arctic data')
    else:
        # Use PlateCarree for mid-latitude data
        proj = ccrs.PlateCarree()
        lon_range = np.max(savelons) - np.min(savelons)
        lat_range = np.max(savelats) - np.min(savelats)
        extent = [np.min(savelons) - 0.1*lon_range, np.max(savelons) + 0.1*lon_range,
                 np.min(savelats) - 0.1*lat_range, np.max(savelats) + 0.1*lat_range]
        print('[INFO] Using PlateCarree projection for mid-latitude data')
    
    # Create the map
    fig = plt.figure(figsize=(12, 10))
    ax = plt.axes(projection=proj)
    
    if is_antarctic:
        # Zoom to Antarctic region (-180 to 180 lon, -90 to -60 lat)
        ax.set_extent([-180, 180, -90, -60], crs=ccrs.PlateCarree())
    elif is_arctic:
        # Zoom to Arctic region (-180 to 180 lon, 60 to 90 lat)
        ax.set_extent([-180, 180, 60, 90], crs=ccrs.PlateCarree())
    else:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    
    # Add geographic features
    ax.add_feature(cfeature.LAND, alpha=0.3)
    ax.add_feature(cfeature.OCEAN, alpha=0.1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.gridlines(draw_labels=False, alpha=0.5)
    
    # Plot all stations as small black circles
    ax.scatter(savelons, savelats, c='black', s=20, alpha=0.7, 
              transform=ccrs.PlateCarree(), label=f'Stations (n={len(savelats)})', zorder=3)
    
    # Draw triad connections using great-circle paths
    for jtri in range(ntri):
        triad_stations = indtri[jtri, :]
        tri_lons = savelons[triad_stations]
        tri_lats = savelats[triad_stations]
        
        # Draw each edge of the triangle as a great-circle path
        for j in range(3):
            start_lon, start_lat = tri_lons[j], tri_lats[j]
            end_lon, end_lat = tri_lons[(j+1) % 3], tri_lats[(j+1) % 3]
            
            # Use cartopy's geodesic plotting for great-circle paths
            ax.plot([start_lon, end_lon], [start_lat, end_lat], 
                   'blue', alpha=0.4, linewidth=1,
                   transform=ccrs.Geodetic(), zorder=2)
    
    # Plot triad centroids as larger red X markers
    ax.scatter(clon, clat, c='red', s=100, marker='x', linewidth=3,
              transform=ccrs.PlateCarree(), label=f'Triad Centroids (n={len(clon)})', zorder=4)
    
    # Add title and legend
    title = f'AELUMA Seismic Network and Triad Centroids'
    if is_antarctic:
        title += ' (Antarctic Data)'
    elif is_arctic:
        title += ' (Arctic Data)'
    
    plt.title(title, fontsize=14, pad=20)
    
    # Create custom legend entries
    try:
        from matplotlib.lines import Line2D
    except Exception:
        Line2D = None
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='black', 
               markersize=6, label=f'Stations (n={len(savelats)})'),
        Line2D([0], [0], color='blue', alpha=0.4, linewidth=2, 
               label=f'Triad Connections'),
        Line2D([0], [0], marker='x', color='red', linewidth=2, markersize=10,
               linestyle='None', label=f'Triad Centroids (n={len(clon)})')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    # Add information text
    info_text = f'Date: 2020-01-01\\nStations: {len(savelats)}\\nTriads: {len(clon)}'
    ax.text(0.02, 0.02, info_text, transform=ax.transAxes, 
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
           fontsize=10, verticalalignment='bottom')
    
    plt.tight_layout()
    
    # Save the plot to the data directory
    date_str = f'{iyr:04d}{month:02d}{day:02d}'
    if is_antarctic:
        map_filename = f'aeluma_network_map_{date_str}_antarctic_flag{seismicflag}.png'
    elif is_arctic:
        map_filename = f'aeluma_network_map_{date_str}_arctic_flag{seismicflag}.png'
    else:
        map_filename = f'aeluma_network_map_{date_str}_flag{seismicflag}.png'
    
    plot_path = os.path.join(Dir, map_filename)
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f'[INFO] Saved network map to {plot_path}')
    
    plt.show()
    print('[INFO] Close plot window to continue...')
    print('OK')

# Clear variables (in Python, usually by deleting or letting GC handle it)
#del ntime, ntri, indtri, mwin, tt
#del velsave, azsave, xcsave, rmssave, asave, tritsum, ttbeam, ampbeam
#del plvel, plazm, ffit, xxcorr, tsum, ampl, tbeam, abeam
#del datasave, datadec

# print(f'[INFO] {gapcounter} traces skipped due to gaps')
# print(f'[INFO] {nodatacounter} traces skipped due to there being no data available')
# print(f'[INFO] {numberdroppedsnr} of traces skipped due to low SNR')
# print(f'[INFO] {julday} year-juldate finished')

stat = 0


# from easyQuake import detection_continuous
# from easyQuake import association_continuous
# from datetime import date
from easyQuake import daterange