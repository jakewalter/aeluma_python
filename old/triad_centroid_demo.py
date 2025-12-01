#!/usr/bin/env python3
"""
Demonstrate where the triad centroid visualization appears in the AELUMA workflow
"""

import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

def simulate_triad_centroids():
    """Create a simplified demo of the triad centroid plotting"""
    
    print("TRIAD CENTROID VISUALIZATION DEMO")
    print("=" * 50)
    
    # Simulate some Antarctic station coordinates (from actual data)
    station_lons = np.array([-166.77, -119.85, -38.07, -106.75, -112.11, 
                            -84.56, -77.85, -2.53, -166.67, -80.02])
    station_lats = np.array([-77.85, -84.27, -70.67, -75.10, -79.47,
                            -84.42, -77.31, -72.01, -76.11, -82.86])
    
    # Simulate triad formation (every 3 stations forms a triad for demo)
    triad_indices = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    
    # Calculate triad centroids (same logic as in AELUMA_driver1.py)
    clon = np.zeros(len(triad_indices))
    clat = np.zeros(len(triad_indices))
    
    for jj in range(len(triad_indices)):
        trilats = station_lats[triad_indices[jj]]
        trilons = station_lons[triad_indices[jj]]
        clon[jj] = np.mean(trilons)  # centroid longitude
        clat[jj] = np.mean(trilats)  # centroid latitude
    
    print(f"Simulated {len(station_lons)} stations")
    print(f"Formed {len(triad_indices)} triads")
    print(f"Calculated {len(clon)} triad centroids")
    print()
    
    # Create the enhanced Antarctic map (same as in AELUMA_driver1.py)
    fig = plt.figure(figsize=(12, 10))
    ax = plt.axes(projection=ccrs.SouthPolarStereo())
    ax.set_global()
    
    # Add geographic features
    ax.add_feature(cfeature.LAND, alpha=0.3)
    ax.add_feature(cfeature.OCEAN, alpha=0.1) 
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.gridlines(draw_labels=False, alpha=0.5)
    
    # Plot all stations as small black circles
    ax.scatter(station_lons, station_lats, c='black', s=50, alpha=0.7,
              transform=ccrs.PlateCarree(), label=f'Stations (n={len(station_lats)})', zorder=3)
    
    # Draw triad connections using great-circle paths
    for i, triad in enumerate(triad_indices):
        tri_lons = station_lons[triad]
        tri_lats = station_lats[triad]
        
        # Draw each edge of the triangle as a great-circle path
        for j in range(3):
            start_lon, start_lat = tri_lons[j], tri_lats[j]
            end_lon, end_lat = tri_lons[(j+1) % 3], tri_lats[(j+1) % 3]
            
            # Use cartopy's geodesic plotting for great-circle paths
            ax.plot([start_lon, end_lon], [start_lat, end_lat], 
                   'b-', alpha=0.6, linewidth=2,
                   transform=ccrs.Geodetic(), zorder=2)
    
    # Plot triad centroids as larger red X markers (THIS IS THE KEY VISUALIZATION!)
    ax.scatter(clon, clat, c='red', s=150, marker='x', linewidth=4,
              transform=ccrs.PlateCarree(), label=f'Triad Centroids (n={len(clon)})', zorder=4)
    
    # Add title and legend
    plt.title('AELUMA Triad Centroid Visualization\\n(Antarctic Data with South Polar Projection)', 
              fontsize=14, pad=20)
    ax.legend(loc='upper right')
    
    # Add information text
    info_text = (f'Stations: {len(station_lats)}\\n'
                f'Triads: {len(clon)}\\n'
                f'Centroids: Red X markers')
    ax.text(0.02, 0.02, info_text, transform=ax.transAxes,
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
           fontsize=10, verticalalignment='bottom')
    
    plt.tight_layout()
    
    # Save the plot
    output_file = 'triad_centroid_demo.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved triad centroid demonstration to: {output_file}")
    
    plt.show()
    
    print()
    print("EXPLANATION:")
    print("-" * 30)
    print("• Black circles = Individual seismic stations")
    print("• Blue lines = Triangular triads connecting 3 stations each")
    print("• Red X markers = Triad centroids (geometric centers)")
    print("• South Polar Stereographic projection preserves Antarctic geometry")
    print()
    print("In the actual AELUMA workflow:")
    print("1. Stations are loaded and filtered")
    print("2. Triads are formed from nearby stations")
    print("3. Centroids are calculated as mean(lat), mean(lon) for each triad")
    print("4. Beam-forming analysis is performed at each centroid")
    print("5. Results are visualized on the Antarctic map")

if __name__ == "__main__":
    simulate_triad_centroids()
