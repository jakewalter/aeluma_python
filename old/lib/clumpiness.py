import numpy as np
import matplotlib.pyplot as plt
from geographiclib.geodesic import Geodesic

def clumpiness(stalats, stalons, srclat, srclon, iplot):
    Nsta = len(stalats)
    geod = Geodesic.WGS84

    # define clumpiness as the mean distance from each station
    # to the source divided by the square root of the number of stations
    # (square root because AREA increases with size of group)

    staclump = []
    az = []
    for lat, lon in zip(stalats, stalons):
        g = geod.Inverse(srclat, srclon, lat, lon)
        staclump.append(g['s12'] / 1000)  # convert to km
        az.append(g['azi1'])

    ermin = min(staclump)  # how far source is from nearest station

    # now get angle from source to receiver subtended by all stations
    meanlat = np.mean(stalats)
    meanlon = np.mean(stalons)
    g = geod.Inverse(srclat, srclon, meanlat, meanlon)
    rrmn = g['s12'] / 1000  # convert to km
    azmn = g['azi1']

    newaz = [(a - azmn + 180) % 360 - 180 for a in az]
    eazpie = max(newaz) - min(newaz)

    if iplot == 1:
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature
            use_cartopy = True
        except ImportError:
            use_cartopy = False
            print("[WARNING] Cartopy not available, using basic plot")
        
        minlat = min([srclat] + stalats)
        maxlat = max([srclat] + stalats)
        minlon = min([srclon] + stalons)
        maxlon = max([srclon] + stalons)
        
        mean_lat = np.mean([srclat] + stalats)
        
        if use_cartopy and (mean_lat < -60 or mean_lat > 60):
            # Use polar projection for polar data
            fig = plt.figure(8, figsize=(10, 8))
            plt.clf()
            
            if mean_lat < -60:
                proj = ccrs.SouthPolarStereo()
                print("[INFO] Using South Polar Stereographic projection")
            else:
                proj = ccrs.NorthPolarStereo()
                print("[INFO] Using North Polar Stereographic projection")
                
            ax = plt.axes(projection=proj)
            
            # Set extent to focus on the data region
            lon_range = maxlon - minlon
            lat_range = maxlat - minlat
            extent = [minlon - 0.2*lon_range, maxlon + 0.2*lon_range,
                     minlat - 0.2*lat_range, maxlat + 0.2*lat_range]
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            
            # Add geographic features
            ax.add_feature(cfeature.LAND, alpha=0.3)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
            ax.gridlines(draw_labels=False, alpha=0.5)
            
            # Plot data using transform
            ax.scatter(stalons, stalats, c='black', s=50, 
                      transform=ccrs.PlateCarree(), label='Stations', zorder=3)
            ax.scatter([srclon], [srclat], c='red', s=100, marker='p', 
                      transform=ccrs.PlateCarree(), label='Source', zorder=4)
            ax.scatter([meanlon], [meanlat], c='red', s=100, marker='s', 
                      transform=ccrs.PlateCarree(), label='Station Centroid', zorder=4)
            
            ax.legend()
            plt.title('Station Geometry and Source Location')
            
        else:
            # Use basic plotting for non-polar data or when cartopy is not available
            plt.figure(8)
            plt.clf()
            plt.plot(stalons, stalats, 'ko', label='Stations')
            plt.plot(srclon, srclat, 'rp', linewidth=2, markersize=8, label='Source')
            plt.plot(meanlon, meanlat, 'rs', linewidth=2, markersize=8, label='Station Centroid')
            plt.ylim([minlat, maxlat])
            plt.xlim([minlon, maxlon])
            plt.xlabel('Longitude')
            plt.ylabel('Latitude')
            plt.title('Station Geometry and Source Location')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.show()
        print('in clumpiness')
        input("Press Enter to continue...")

    return ermin, eazpie
