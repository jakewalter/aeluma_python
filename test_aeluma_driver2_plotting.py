#!/usr/bin/env python3
"""
Test script for AELUMA_driver2 plotting functionality
Creates synthetic Antarctic detection data to test plotting including polar stereographic projections
"""

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta, date
import os
import sys
import time

# Import AELUMA libraries
from lib import *

def create_synthetic_antarctic_data():
    """Create synthetic detection data for Antarctic region"""
    
    # Antarctic station coordinates (real stations from existing network)
    antarctic_stations = {
        'SBA': (-77.8492, 166.7572),    # Scott Base
        'VNDA': (-77.5170, 161.8500),  # Vanda
        'PMSA': (-64.7744, -64.0489),  # Palmer Station
        'BYRD': (-80.0194, -119.5300), # Byrd
        'WAIS': (-79.4633, -112.0867), # West Antarctic Ice Sheet
        'BEAR': (-74.5578, 111.8417),  # Bear Peninsula
        'DRV': (-66.6650, 140.0017),   # Dumont d'Urville
        'CASY': (-66.2790, 110.5267),  # Casey
        'DAV': (-68.5767, 77.9717),    # Davis
        'MAW': (-67.6050, 62.8700),    # Mawson
    }
    
    # Create synthetic detection events around Antarctic Peninsula and Ross Sea
    np.random.seed(42)  # For reproducible results
    
    # Event locations (Antarctic Peninsula and Ross Sea regions)
    event_lats = np.array([-75.2, -78.5, -72.1, -76.8, -74.3])
    event_lons = np.array([-68.4, 165.2, -158.7, -145.2, -102.8])
    event_times = np.array([3600, 7200, 14400, 18000, 21600])  # seconds from start of day
    
    # Generate detections for each event (multiple triads per event)
    all_detections = []
    
    for i, (lat, lon, time_sec) in enumerate(zip(event_lats, event_lons, event_times)):
        # Add some scatter around each event location
        n_detections = np.random.randint(8, 15)  # 8-15 detections per event
        
        for j in range(n_detections):
            # Add noise to location
            det_lat = lat + np.random.normal(0, 0.5)  # 0.5 degree std
            det_lon = lon + np.random.normal(0, 1.0)  # 1.0 degree std
            det_time = time_sec + np.random.normal(0, 60)  # 60 sec std
            
            # Synthetic detection properties
            detection = {
                'trilat': det_lat,
                'trilon': det_lon,
                'ttsig': det_time,
                'ampsig': np.random.lognormal(2, 1),  # log-normal amplitude
                'xcorr': np.random.uniform(0.6, 0.95),  # cross-correlation
                'phasevel': np.random.uniform(3000, 4500),  # phase velocity m/s
                'azmth': np.random.uniform(0, 360),  # azimuth
                'tsumcloud': np.random.uniform(1, 5),
                'rmscloud': np.random.uniform(0.1, 0.5),
                'acloud': np.random.uniform(10, 50),
                'ntriad': j % 10  # triad index
            }
            all_detections.append(detection)
    
    # Convert to arrays
    detectv = np.zeros((11, len(all_detections)))
    for i, det in enumerate(all_detections):
        detectv[0, i] = det['trilat']
        detectv[1, i] = det['trilon'] 
        detectv[2, i] = det['ttsig']
        detectv[3, i] = det['ampsig']
        detectv[4, i] = det['xcorr']
        detectv[5, i] = det['phasevel']
        detectv[6, i] = det['azmth']
        detectv[7, i] = det['tsumcloud']
        detectv[8, i] = det['rmscloud']
        detectv[9, i] = det['acloud']
        detectv[10, i] = det['ntriad']
    
    # Station data
    station_names = list(antarctic_stations.keys())
    stalats = np.array([antarctic_stations[name][0] for name in station_names])
    stalons = np.array([antarctic_stations[name][1] for name in station_names])
    
    return detectv, stalats, stalons

def test_antarctic_plotting():
    """Test the plotting functionality with Antarctic data"""
    
    print("Testing AELUMA_driver2 plotting with synthetic Antarctic data")
    print("=" * 60)
    
    # Create synthetic data
    detectv, stalats, stalons = create_synthetic_antarctic_data()
    
    # Extract detection data
    trilat = detectv[0, :]
    trilon = detectv[1, :]
    ttsig = detectv[2, :]
    ampsig = detectv[3, :]
    xcorr = detectv[4, :]
    phasevel = detectv[5, :]
    azmth = detectv[6, :]
    ndetect = len(trilat)
    
    print(f"Generated {ndetect} synthetic detections")
    print(f"Latitude range: {np.min(trilat):.2f} to {np.max(trilat):.2f}")
    print(f"Longitude range: {np.min(trilon):.2f} to {np.max(trilon):.2f}")
    
    # Test 1: Basic detection plots
    print("\n1. Testing basic detection property plots...")
    
    fig, axs = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    fig.suptitle('Antarctic Seismic Detection Properties vs Time')

    axs[0].semilogy(ttsig / 3600, ampsig, 'k.', markersize=4)
    axs[0].grid(True)
    axs[0].set_ylabel('Amplitude')
    axs[0].set_title('Amplitude vs Time')

    axs[1].plot(ttsig / 3600, xcorr, 'b.', markersize=4)
    axs[1].grid(True)
    axs[1].set_ylabel('Cross-correlation')
    axs[1].set_title('Cross-correlation vs Time')

    axs[2].plot(ttsig / 3600, phasevel/1000, 'k.', markersize=4)  # Convert to km/s
    axs[2].grid(True)
    axs[2].set_ylabel('Phase Velocity (km/s)')
    axs[2].set_title('Phase Velocity vs Time')

    axs[3].plot(ttsig / 3600, azmth, 'r.', markersize=4)
    axs[3].grid(True)
    axs[3].set_ylabel('Azimuth (deg)')
    axs[3].set_ylim([0, 360])
    axs[3].set_title('Azimuth vs Time')
    axs[3].set_xlabel('Time (hours)')
    axs[3].set_xlim([0, 24])

    plt.tight_layout()
    plt.savefig('antarctic_detection_properties.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Test 2: Geographic map with polar projection
    print("\n2. Testing geographic map with polar stereographic projection...")
    
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        
        # Determine if data is Antarctic
        mean_lat = np.mean(trilat)
        print(f"Mean latitude: {mean_lat:.1f}°")
        
        if mean_lat < -60:
            print("Using South Polar Stereographic projection for Antarctic data")
            proj = ccrs.SouthPolarStereo()
            extent = [-180, 180, -90, -60]
        else:
            print("Using PlateCarree projection")
            proj = ccrs.PlateCarree()
            extent = [np.min(trilon)-5, np.max(trilon)+5, np.min(trilat)-2, np.max(trilat)+2]
        
        fig = plt.figure(figsize=(12, 10))
        ax = plt.axes(projection=proj)
        
        if mean_lat < -60:
            ax.set_extent(extent, ccrs.PlateCarree())
        else:
            ax.set_extent(extent, ccrs.PlateCarree())
        
        # Add map features
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax.add_feature(cfeature.LAND, color='lightgray', alpha=0.5)
        ax.add_feature(cfeature.OCEAN, color='lightblue', alpha=0.3)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3)
        ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        
        # Plot stations
        station_scatter = ax.scatter(stalons, stalats, c='blue', s=80, marker='^', 
                                   transform=ccrs.PlateCarree(), label='Stations', 
                                   edgecolors='black', linewidth=1, zorder=5)
        
        # Plot detections colored by time
        detection_scatter = ax.scatter(trilon, trilat, c=ttsig/3600, s=30, 
                                     transform=ccrs.PlateCarree(), cmap='viridis',
                                     label='Detections', alpha=0.7, zorder=3)
        
        # Add colorbar
        cbar = plt.colorbar(detection_scatter, ax=ax, shrink=0.8)
        cbar.set_label('Detection Time (hours)')
        
        ax.legend(loc='upper right')
        plt.title('Antarctic Seismic Network and Detections\n(South Polar Stereographic Projection)', 
                 fontsize=14, pad=20)
        
        plt.savefig('antarctic_network_polar_map.png', dpi=150, bbox_inches='tight')
        plt.show()
        
    except ImportError:
        print("Cartopy not available, testing with basic matplotlib...")
        
        # Fallback to basic matplotlib
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot detections colored by time
        scatter = ax.scatter(trilon, trilat, c=ttsig/3600, s=30, cmap='viridis', alpha=0.7)
        
        # Plot stations
        ax.scatter(stalons, stalats, c='blue', s=80, marker='^', 
                  label='Stations', edgecolors='black', linewidth=1)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Detection Time (hours)')
        
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.title('Antarctic Seismic Network and Detections')
        
        plt.savefig('antarctic_network_basic_map.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    # Test 3: Cluster visualization (simulate finding clusters)
    print("\n3. Testing cluster visualization...")
    
    # Simulate cluster finding (group detections by proximity)
    from sklearn.cluster import DBSCAN
    
    # Cluster detections geographically
    coords = np.column_stack([trilat, trilon])
    clustering = DBSCAN(eps=2.0, min_samples=3).fit(coords)  # 2 degree proximity
    cluster_labels = clustering.labels_
    
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    print(f"Found {n_clusters} clusters using DBSCAN")
    
    # Plot clusters
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot each cluster with different colors
    colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))
    
    for cluster_id in set(cluster_labels):
        if cluster_id == -1:
            # Noise points
            mask = cluster_labels == cluster_id
            ax.scatter(trilon[mask], trilat[mask], c='gray', s=20, alpha=0.5, 
                      label='Noise', marker='x')
        else:
            mask = cluster_labels == cluster_id
            color = colors[cluster_id % len(colors)]
            ax.scatter(trilon[mask], trilat[mask], c=[color], s=40, alpha=0.8,
                      label=f'Cluster {cluster_id+1}')
    
    # Plot stations
    ax.scatter(stalons, stalats, c='blue', s=80, marker='^', 
              label='Stations', edgecolors='black', linewidth=1)
    
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude') 
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.title('Antarctic Detection Clusters')
    plt.tight_layout()
    
    plt.savefig('antarctic_detection_clusters.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n4. Testing clumpiness calculation...")
    
    # Test clumpiness function for each cluster
    for cluster_id in set(cluster_labels):
        if cluster_id != -1 and np.sum(cluster_labels == cluster_id) > 3:
            mask = cluster_labels == cluster_id
            cluster_lats = trilat[mask]
            cluster_lons = trilon[mask]
            
            # Calculate cluster centroid
            centroid_lat = np.mean(cluster_lats)
            centroid_lon = np.mean(cluster_lons)
            
            print(f"\nCluster {cluster_id+1}:")
            print(f"  Centroid: {centroid_lat:.2f}°, {centroid_lon:.2f}°")
            print(f"  Detections: {np.sum(mask)}")
            
            try:
                ermin_km, eazpie_deg = clumpiness(cluster_lats, cluster_lons, 
                                                centroid_lat, centroid_lon, 0)
                print(f"  Min distance to station: {ermin_km:.1f} km")
                print(f"  Azimuthal pie: {eazpie_deg:.1f}°")
            except Exception as e:
                print(f"  Clumpiness calculation failed: {e}")
    
    print("\n✅ Antarctic plotting tests completed!")
    print("Generated plots:")
    print("  - antarctic_detection_properties.png")
    print("  - antarctic_network_polar_map.png (or antarctic_network_basic_map.png)")
    print("  - antarctic_detection_clusters.png")

if __name__ == "__main__":
    test_antarctic_plotting()
