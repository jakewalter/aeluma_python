#!/usr/bin/env python3
"""
Comparison of great-circle vs straight-line triad connections
"""

import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

def compare_triad_plotting():
    """Compare straight-line vs great-circle triad connections"""
    
    print("TRIAD CONNECTION COMPARISON")
    print("=" * 50)
    
    # Simulate Antarctic station coordinates with large separations
    station_lons = np.array([-120, -60, 0, -150, -90, -30])
    station_lats = np.array([-75, -78, -72, -80, -82, -76])
    
    # Form two triads for demonstration
    triad_indices = np.array([[0, 1, 2], [3, 4, 5]])
    
    # Create side-by-side comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8), 
                                   subplot_kw={'projection': ccrs.SouthPolarStereo()})
    
    # Configure both subplots
    for ax in [ax1, ax2]:
        ax.set_global()
        ax.add_feature(cfeature.LAND, alpha=0.3)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax.gridlines(draw_labels=False, alpha=0.5)
        
        # Plot stations
        ax.scatter(station_lons, station_lats, c='red', s=80, 
                  transform=ccrs.PlateCarree(), zorder=3)
    
    # Left panel: OLD method (straight lines in projected coordinates)
    ax1.set_title('OLD: Straight Lines\\n(Jagged in polar projection)', fontsize=14, fontweight='bold')
    
    for i, triad in enumerate(triad_indices):
        tri_lons = station_lons[triad]
        tri_lats = station_lats[triad]
        
        # Close the triangle by adding first point at the end
        tri_lons_closed = np.append(tri_lons, tri_lons[0])
        tri_lats_closed = np.append(tri_lats, tri_lats[0])
        
        # OLD method: straight lines with PlateCarree transform
        ax1.plot(tri_lons_closed, tri_lats_closed, 'b-', linewidth=3, alpha=0.8,
                transform=ccrs.PlateCarree(), zorder=2)
    
    # Right panel: NEW method (great-circle paths)
    ax2.set_title('NEW: Great-Circle Paths\\n(Smooth geodesic lines)', fontsize=14, fontweight='bold')
    
    for i, triad in enumerate(triad_indices):
        tri_lons = station_lons[triad]
        tri_lats = station_lats[triad]
        
        # NEW method: great-circle paths with Geodetic transform
        for j in range(3):
            start_lon, start_lat = tri_lons[j], tri_lats[j]
            end_lon, end_lat = tri_lons[(j+1) % 3], tri_lats[(j+1) % 3]
            
            ax2.plot([start_lon, end_lon], [start_lat, end_lat], 
                    'b-', linewidth=3, alpha=0.8,
                    transform=ccrs.Geodetic(), zorder=2)
    
    plt.suptitle('Triad Connection Comparison: Antarctic Data\\nSouth Polar Stereographic Projection', 
                 fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    
    # Save the comparison
    output_file = 'triad_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved comparison to: {output_file}")
    
    plt.show()
    
    print()
    print("KEY DIFFERENCES:")
    print("-" * 30)
    print("LEFT (OLD):")
    print("• Uses PlateCarree coordinate transform")
    print("• Draws straight lines in projected space")
    print("• Results in jagged, distorted paths")
    print("• Does not represent true Earth distances")
    print()
    print("RIGHT (NEW):")
    print("• Uses Geodetic coordinate transform")
    print("• Draws true great-circle paths")
    print("• Results in smooth, curved paths")
    print("• Represents actual shortest paths on Earth")
    print()
    print("The great-circle method is especially important for:")
    print("• Polar projections (Antarctic/Arctic data)")
    print("• Large geographic separations between stations")
    print("• Accurate representation of seismic wave paths")

if __name__ == "__main__":
    compare_triad_plotting()
