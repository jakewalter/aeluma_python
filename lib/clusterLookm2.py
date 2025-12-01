import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader
from cartopy.feature import ShapelyFeature

def clusterLookm2(ptlat, ptlon, ttsig, azmth, indices, srclat, srclon):
        scale = 0.7

        len_indices = len(indices)
        mint = np.min(ttsig[indices])
        maxt = np.max(ttsig[indices])
        range_t = maxt - mint
        color = plt.cm.jet
        ncol = color.N
        latlim = [np.floor(np.min(ptlat[indices])) - 1, np.ceil(np.max(ptlat[indices])) + 1]
        lonlim = [np.floor(np.min(ptlon[indices])) - 1, np.ceil(np.max(ptlon[indices])) + 1]

        # Determine appropriate projection based on latitude
        mean_lat = np.mean(ptlat[indices])
        
        if mean_lat < -60:
            # Antarctic data - use South Polar Stereographic
            projection = ccrs.SouthPolarStereo()
            print("[INFO] Using South Polar Stereographic projection for cluster visualization")
        elif mean_lat > 60:
            # Arctic data - use North Polar Stereographic  
            projection = ccrs.NorthPolarStereo()
            print("[INFO] Using North Polar Stereographic projection for cluster visualization")
        else:
            # Mid-latitude data - use Mollweide
            projection = ccrs.Mollweide()
            print("[INFO] Using Mollweide projection for cluster visualization")

        fig, ax = plt.subplots(figsize=(12, 10), subplot_kw={'projection': projection})
        
        if mean_lat < -60 or mean_lat > 60:
            # For polar projections, set extent to focus on data
            lat_range = latlim[1] - latlim[0]
            lon_range = lonlim[1] - lonlim[0]
            extent = [lonlim[0] - 0.1*lon_range, lonlim[1] + 0.1*lon_range,
                     latlim[0] - 0.1*lat_range, latlim[1] + 0.1*lat_range]
            ax.set_extent(extent, crs=ccrs.PlateCarree())
        else:
            ax.set_extent([lonlim[0], lonlim[1], latlim[0], latlim[1]], crs=ccrs.PlateCarree())

        # Add geographic features
        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(cfeature.BORDERS, alpha=0.5)
        if not (mean_lat < -60 or mean_lat > 60):  # Don't add states for polar regions
            ax.add_feature(cfeature.STATES, edgecolor='0.6')
        ax.add_feature(cfeature.LAND, alpha=0.1)
        ax.gridlines(draw_labels=False, alpha=0.5)

        # Plot all points in light color
        ax.scatter(ptlon, ptlat, color='0.6', s=10, alpha=0.5, transform=ccrs.PlateCarree())

        # Calculate arrow orientations
        orient = (azmth[indices] + 180) % 360
        px = scale * np.cos(np.radians(orient))
        py = scale * np.sin(np.radians(orient))
        x = ptlat[indices]
        y = ptlon[indices]
        time = ttsig[indices]

        # Plot arrows showing propagation direction
        ax.quiver(y, x, px, py, color='k', alpha=0.7, transform=ccrs.PlateCarree(), width=0.002)
        
        # Plot detection points colored by time
        scatter = ax.scatter(y, x, c=time / 60, cmap='jet', s=25, 
                           transform=ccrs.PlateCarree(), edgecolors='k', linewidth=0.5)

        # Add colorbar
        plt.colorbar(scatter, ax=ax, orientation='vertical', 
                    label='Time (minutes after start of day)', shrink=0.8)

        # Add text annotation
        ax.text(0.02, 0.98, f'{len_indices} detections', transform=ax.transAxes,
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
               verticalalignment='top', fontsize=12)

        # Plot source location if provided
        if srclat is not None and srclon is not None:
                ax.scatter([srclon], [srclat], c='red', s=100, marker='*', 
                          edgecolors='black', linewidth=1, 
                          transform=ccrs.PlateCarree(), label='Source', zorder=5)
                ax.legend()

        # Add title
        title = 'Seismic Event Cluster Analysis'
        if mean_lat < -60:
            title += ' (Antarctic)'
        elif mean_lat > 60:
            title += ' (Arctic)'
        plt.title(title, fontsize=14)

        plt.tight_layout()
        plt.show()
