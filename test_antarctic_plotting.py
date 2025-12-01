#!/usr/bin/env python3
"""
Test script to demonstrate the enhanced Antarctic plotting capabilities
"""

import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from obspy import read_inventory
import glob

def demo_antarctic_plotting():
    """Demonstrate the enhanced Antarctic seismic network plotting"""
    
    print("AELUMA Antarctic Plotting Demo")
    print("=" * 50)
    
    # Load station coordinates from XML files
    xml_files = glob.glob('/Users/jwalter/python/20200101/*.xml')
    print(f"Loading station coordinates from {len(xml_files)} XML files...")
    
    stalats = []
    stalons = []
    station_codes = []
    
    for xml_file in xml_files:
        try:
            inv = read_inventory(xml_file)
            for net in inv:
                for sta in net:
                    stalats.append(sta.latitude)
                    stalons.append(sta.longitude)
                    station_codes.append(f"{net.code}.{sta.code}")
        except:
            pass
    
    stalats = np.array(stalats)
    stalons = np.array(stalons)
    
    print(f"Loaded {len(stalats)} stations")
    print(f"Latitude range: {stalats.min():.1f}° to {stalats.max():.1f}°")
    print(f"Longitude range: {stalons.min():.1f}° to {stalons.max():.1f}°")
    print(f"Mean latitude: {stalats.mean():.1f}°")
    
    # Create Antarctic network map
    fig = plt.figure(figsize=(14, 12))
    
    # Use South Polar Stereographic projection
    ax = plt.axes(projection=ccrs.SouthPolarStereo())
    
    # Zoom to Antarctic region instead of global view
    # Set extent to focus on Antarctic continent (-180 to 180 lon, -90 to -60 lat)
    ax.set_extent([-180, 180, -90, -60], crs=ccrs.PlateCarree())
    
    # Add geographic features
    ax.add_feature(cfeature.LAND, color='lightgray', alpha=0.5)
    ax.add_feature(cfeature.OCEAN, color='lightblue', alpha=0.3)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, alpha=0.5)
    
    # Add gridlines
    gl = ax.gridlines(draw_labels=True, alpha=0.5, linestyle='--')
    gl.xlabel_style = {'size': 10}
    gl.ylabel_style = {'size': 10}
    
    # Plot all stations
    scatter = ax.scatter(stalons, stalats, c='red', s=60, alpha=0.8, 
                        transform=ccrs.PlateCarree(), 
                        edgecolors='darkred', linewidth=1, zorder=3)
    
    # Add some station labels for major stations
    major_stations = ['SBA', 'PMSA', 'VNDA', 'BYRD', 'WAIS']
    for i, code in enumerate(station_codes):
        station_name = code.split('.')[-1]
        if station_name in major_stations:
            ax.annotate(station_name, 
                       xy=(stalons[i], stalats[i]), 
                       xytext=(5, 5), textcoords='offset points',
                       transform=ccrs.PlateCarree(),
                       fontsize=8, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', 
                                facecolor='yellow', alpha=0.7))
    
    # Add title and labels
    plt.title('Antarctic Seismic Network\\nAELUMA Analysis - January 1, 2020', 
              fontsize=16, fontweight='bold', pad=20)
    
    # Add information box
    info_text = (f'Total Stations: {len(stalats)}\\n'
                f'Latitude Range: {stalats.min():.1f}° to {stalats.max():.1f}°\\n'
                f'Mean Latitude: {stalats.mean():.1f}°\\n'
                f'Projection: South Polar Stereographic')
    
    ax.text(0.02, 0.02, info_text, transform=ax.transAxes,
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
           fontsize=11, verticalalignment='bottom')
    
    # Add legend
    ax.scatter([], [], c='red', s=60, label='Seismic Stations', alpha=0.8)
    ax.legend(loc='upper right', framealpha=0.9)
    
    plt.tight_layout()
    
    # Save the plot
    output_file = 'antarctic_demo_map.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\\nSaved demonstration map to: {output_file}")
    
    plt.show()
    
    # Create a comparison plot showing different projections
    fig, axes = plt.subplots(1, 2, figsize=(20, 8), 
                            subplot_kw={'projection': ccrs.PlateCarree()})
    
    # Left panel: Standard PlateCarree projection
    ax1 = axes[0]
    ax1.set_global()
    ax1.add_feature(cfeature.LAND, alpha=0.3)
    ax1.add_feature(cfeature.COASTLINE)
    ax1.gridlines(draw_labels=True, alpha=0.5)
    ax1.scatter(stalons, stalats, c='red', s=40, transform=ccrs.PlateCarree())
    ax1.set_title('Standard PlateCarree Projection\\n(Distorted at poles)', fontsize=12)
    
    # Right panel: Orthographic centered on South Pole
    ax2 = plt.subplot(1, 2, 2, projection=ccrs.Orthographic(central_longitude=0, central_latitude=-90))
    ax2.set_global()
    ax2.add_feature(cfeature.LAND, alpha=0.3)
    ax2.add_feature(cfeature.COASTLINE)
    ax2.gridlines(alpha=0.5)
    ax2.scatter(stalons, stalats, c='red', s=40, transform=ccrs.PlateCarree())
    ax2.set_title('Orthographic Projection\\n(Antarctic View)', fontsize=12)
    
    plt.suptitle('Projection Comparison for Antarctic Data', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    comparison_file = 'projection_comparison.png'
    plt.savefig(comparison_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved projection comparison to: {comparison_file}")
    
    plt.show()
    
    print("\\nDemo completed successfully!")
    print("Enhanced plotting features:")
    print("- Automatic detection of polar vs mid-latitude data")
    print("- South Polar Stereographic projection for Antarctic data")
    print("- Enhanced geographic features and labels")
    print("- Improved station and triad visualization")

if __name__ == "__main__":
    demo_antarctic_plotting()
