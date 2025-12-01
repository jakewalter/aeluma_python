#!/usr/bin/env python3
"""
Script to read and analyze the AELUMA binary output file
"""
import numpy as np
import struct
import os
import matplotlib.pyplot as plt

def read_triads_binary(filename):
    """Read AELUMA triads binary output file"""
    print(f"Reading binary file: {filename}")
    print(f"File size: {os.path.getsize(filename)} bytes")
    
    with open(filename, 'rb') as fid:
        # Read station info
        nsta = struct.unpack('f', fid.read(4))[0]
        print(f"Number of stations: {int(nsta)}")
        
        savelats = np.frombuffer(fid.read(int(nsta) * 4), dtype=np.float32)
        savelons = np.frombuffer(fid.read(int(nsta) * 4), dtype=np.float32)
        
        print(f"Station latitudes range: {np.min(savelats):.2f} to {np.max(savelats):.2f}")
        print(f"Station longitudes range: {np.min(savelons):.2f} to {np.max(savelons):.2f}")
        
        # Read triad info
        ntri = struct.unpack('f', fid.read(4))[0]
        print(f"Number of triads: {int(ntri)}")
        
        indtri = np.frombuffer(fid.read(int(ntri) * 3 * 4), dtype=np.float32).reshape(int(ntri), 3)
        fband = np.frombuffer(fid.read(2 * 4), dtype=np.float32)
        
        print(f"Frequency band: {fband[0]:.3f} - {fband[1]:.3f} Hz")
        print(f"Triad indices shape: {indtri.shape}")
        
        # Read tau-p outputs
        mwin = struct.unpack('f', fid.read(4))[0]
        print(f"Number of time windows: {int(mwin)}")
        
        tt = np.frombuffer(fid.read(int(mwin) * 4), dtype=np.float32)
        velsave = np.frombuffer(fid.read(int(ntri) * int(mwin) * 4), dtype=np.float32).reshape(int(ntri), int(mwin))
        azsave = np.frombuffer(fid.read(int(ntri) * int(mwin) * 4), dtype=np.float32).reshape(int(ntri), int(mwin))
        xcsave = np.frombuffer(fid.read(int(ntri) * int(mwin) * 4), dtype=np.float32).reshape(int(ntri), int(mwin))
        rmssave = np.frombuffer(fid.read(int(ntri) * int(mwin) * 4), dtype=np.float32).reshape(int(ntri), int(mwin))
        asave = np.frombuffer(fid.read(int(ntri) * int(mwin) * 4), dtype=np.float32).reshape(int(ntri), int(mwin))
        tritsum = np.frombuffer(fid.read(int(ntri) * int(mwin) * 4), dtype=np.float32).reshape(int(ntri), int(mwin))
        ttbeam = np.frombuffer(fid.read(int(ntri) * int(mwin) * 4), dtype=np.float32).reshape(int(ntri), int(mwin))
        ampbeam = np.frombuffer(fid.read(int(ntri) * int(mwin) * 4), dtype=np.float32).reshape(int(ntri), int(mwin))
        
        print(f"Time range: {np.min(tt):.1f} to {np.max(tt):.1f} seconds")
        print(f"Velocity range: {np.min(velsave[velsave > -9]):.2f} to {np.max(velsave[velsave > -9]):.2f} km/s")
        print(f"Azimuth range: {np.min(azsave[azsave < 360]):.1f} to {np.max(azsave[azsave < 360]):.1f} degrees")
        print(f"Cross-correlation range: {np.min(xcsave):.3f} to {np.max(xcsave):.3f}")
        print(f"RMS range: {np.min(rmssave):.3f} to {np.max(rmssave):.3f}")
        
        # Check for reasonable values
        print("\n=== Data Quality Check ===")
        valid_vels = velsave[(velsave > -9) & (velsave < 10)]  # Reasonable surface wave velocities
        valid_azs = azsave[(azsave >= 0) & (azsave <= 360)]
        valid_xcorr = xcsave[(xcsave >= 0) & (xcsave <= 1)]
        
        print(f"Valid velocities: {len(valid_vels)}/{velsave.size} ({100*len(valid_vels)/velsave.size:.1f}%)")
        print(f"Valid azimuths: {len(valid_azs)}/{azsave.size} ({100*len(valid_azs)/azsave.size:.1f}%)")
        print(f"Valid cross-correlations: {len(valid_xcorr)}/{xcsave.size} ({100*len(valid_xcorr)/xcsave.size:.1f}%)")
        
        return {
            'nsta': int(nsta), 'savelats': savelats, 'savelons': savelons,
            'ntri': int(ntri), 'indtri': indtri, 'fband': fband, 'mwin': int(mwin),
            'tt': tt, 'velsave': velsave, 'azsave': azsave, 'xcsave': xcsave,
            'rmssave': rmssave, 'asave': asave, 'tritsum': tritsum,
            'ttbeam': ttbeam, 'ampbeam': ampbeam
        }

def plot_results(data):
    """Create plots of the analysis results"""
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Station map
    plt.subplot(2, 3, 1)
    plt.scatter(data['savelons'], data['savelats'], c='red', s=50, marker='^')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title('Station Locations')
    plt.grid(True)
    
    # Plot 2: Velocity vs time for all triads
    plt.subplot(2, 3, 2)
    for i in range(data['ntri']):
        valid_mask = data['velsave'][i, :] > -9
        if np.any(valid_mask):
            plt.plot(data['tt'][valid_mask], data['velsave'][i, valid_mask], '-', alpha=0.7, label=f'Triad {i+1}')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Velocity (km/s)')
    plt.title('Surface Wave Velocities')
    plt.grid(True)
    plt.ylim(0, 6)
    
    # Plot 3: Azimuth vs time
    plt.subplot(2, 3, 3)
    for i in range(data['ntri']):
        valid_mask = (data['azsave'][i, :] >= 0) & (data['azsave'][i, :] <= 360)
        if np.any(valid_mask):
            plt.plot(data['tt'][valid_mask], data['azsave'][i, valid_mask], '.', alpha=0.7, label=f'Triad {i+1}')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Azimuth (degrees)')
    plt.title('Back Azimuths')
    plt.grid(True)
    plt.ylim(0, 360)
    
    # Plot 4: Cross-correlation vs time
    plt.subplot(2, 3, 4)
    for i in range(data['ntri']):
        valid_mask = data['xcsave'][i, :] >= 0
        if np.any(valid_mask):
            plt.plot(data['tt'][valid_mask], data['xcsave'][i, valid_mask], '-', alpha=0.7, label=f'Triad {i+1}')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Cross-correlation')
    plt.title('Cross-correlation Coefficients')
    plt.grid(True)
    plt.ylim(0, 1)
    
    # Plot 5: RMS vs time
    plt.subplot(2, 3, 5)
    for i in range(data['ntri']):
        valid_mask = data['rmssave'][i, :] >= 0
        if np.any(valid_mask):
            plt.plot(data['tt'][valid_mask], data['rmssave'][i, valid_mask], '-', alpha=0.7, label=f'Triad {i+1}')
    plt.xlabel('Time (seconds)')
    plt.ylabel('RMS')
    plt.title('RMS Values')
    plt.grid(True)
    
    # Plot 6: Histogram of velocities
    plt.subplot(2, 3, 6)
    valid_vels = data['velsave'][(data['velsave'] > -9) & (data['velsave'] < 10)]
    if len(valid_vels) > 0:
        plt.hist(valid_vels, bins=30, alpha=0.7, edgecolor='black')
        plt.xlabel('Velocity (km/s)')
        plt.ylabel('Count')
        plt.title('Velocity Distribution')
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('/Users/jwalter/aeluma_python/binary_analysis_plots.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nPlots saved to: /Users/jwalter/aeluma_python/binary_analysis_plots.png")

if __name__ == "__main__":
    # Read and analyze the binary file
    binary_file = "/Users/jwalter/python/2020/triadsraw_1_2020_flag3.out"
    
    if os.path.exists(binary_file):
        data = read_triads_binary(binary_file)
        plot_results(data)
    else:
        print(f"Binary file not found: {binary_file}")
