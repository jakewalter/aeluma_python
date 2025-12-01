import argparse
import os
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.patches import Ellipse
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning, message="The handle 'handle' has a label of '_nolegend_' which cannot be automatically added to the legend.")

def get_day_folders(project_folder):
    """Returns a sorted list of valid day folder paths."""
    day_folders = []
    for item in os.listdir(project_folder):
        path = os.path.join(project_folder, item)
        if os.path.isdir(path) and item.isdigit() and len(item) == 8:
            day_folders.append(path)
    print(f"[DEBUG] Found {len(day_folders)} day folders: {day_folders}")
    return sorted(day_folders)

def read_station_locations(day_folders, seismicflag):
    """Reads unique station locations from all StationLocs files."""
    stations = set()
    for day_folder in day_folders:
        search_path = os.path.join(day_folder, f"StationLocs_*_flag{seismicflag}.txt")
        station_files = glob.glob(search_path)
        print(f"[DEBUG] Searching for station files in {day_folder}: {station_files}")
        for station_file in station_files:
            try:
                data = np.loadtxt(station_file, usecols=(0, 1), ndmin=2, skiprows=1)
                print(f"[DEBUG] Read {data.shape[0]} stations from {station_file}")
                for lon, lat in data:
                    stations.add((lon, lat))
            except (IOError, StopIteration, ValueError) as e:
                print(f"Warning: Could not read or parse station file {station_file}: {e}")
    print(f"[DEBUG] Total unique stations found: {len(stations)}")
    return np.array(list(stations)) if stations else np.empty((0, 2))

def read_source_locations(day_folders, seismicflag):
    """Reads all source locations and ellipse data from SourceLocs files."""
    sources = []
    for day_folder in day_folders:
        search_path = os.path.join(day_folder, f"SourceLocs_*_flag{seismicflag}.txt")
        source_files = glob.glob(search_path)
        print(f"[DEBUG] Searching for source files in {day_folder}: {source_files}")
        for source_file in source_files:
            try:
                # Read Lat, Lon, EMinAx, EMajAx, ElAngl, Vslow (slowness)
                data = np.loadtxt(source_file, skiprows=1, usecols=(6, 7, 8, 9, 10, 12), ndmin=2)
                print(f"[DEBUG] Read {data.shape[0]} sources from {source_file}")
                if data.size > 0:
                    sources.extend(data)
            except (IOError, StopIteration, ValueError) as e:
                print(f"Warning: Could not read or parse source file {source_file}: {e}")
    print(f"[DEBUG] Total sources found: {len(sources)}")
    return np.array(sources) if sources else np.empty((0, 6))

def read_coarse_locations(day_folders, seismicflag):
    """Reads all coarse locations from CoarseLocs files (lat, lon, min_ax, maj_ax, ang, vslow)."""
    coarse_sources = []
    for day_folder in day_folders:
        search_path = os.path.join(day_folder, f"CoarseLocs_*_flag{seismicflag}.txt")
        coarse_files = glob.glob(search_path)
        print(f"[DEBUG] Searching for coarse files in {day_folder}: {coarse_files}")
        for coarse_file in coarse_files:
            try:
                # Try to read: Lat, Lon, EMinAx, EMajAx, ElAngl, Vslow (columns 6,7,8,9,10,12)
                data = np.loadtxt(coarse_file, skiprows=1, usecols=(6, 7, 8, 9, 10, 12), ndmin=2)
                print(f"[DEBUG] Read {data.shape[0]} coarse sources from {coarse_file}")
                if data.size > 0:
                    coarse_sources.extend(data)
            except (IOError, StopIteration, ValueError) as e:
                print(f"Warning: Could not read or parse coarse file {coarse_file}: {e}")
    print(f"[DEBUG] Total coarse sources found: {len(coarse_sources)}")
    return np.array(coarse_sources) if coarse_sources else np.empty((0, 6))

def create_projection(avg_lat):
    """Creates a suitable map projection based on average latitude."""
    if abs(avg_lat) > 60:
        return ccrs.SouthPolarStereo() if avg_lat < 0 else ccrs.NorthPolarStereo()
    return ccrs.PlateCarree()



def plot_map(stations, sources, seismicflag, project_folder):
    """Creates and saves a map of all stations, sources, and error ellipses."""
    if sources.size == 0:
        print(f"No source locations found for seismicflag {seismicflag}. Cannot generate plot.")
        return

    # Determine map bounds from event (source) locations only
    if sources.size > 0:
        event_lons = sources[:, 1]
        event_lats = sources[:, 0]
    else:
        print("No event locations to plot.")
        return

    # Calculate tight bounds with minimal padding
    min_lon, max_lon = np.min(event_lons), np.max(event_lons)
    min_lat, max_lat = np.min(event_lats), np.max(event_lats)
    avg_lat = np.mean(event_lats)
    # Padding: 2% of range, but at least 0.05 deg
    lon_pad = max((max_lon - min_lon) * 0.02, 0.05)
    lat_pad = max((max_lat - min_lat) * 0.02, 0.05)

    if avg_lat < -60:  # Antarctic region
        projection = ccrs.SouthPolarStereo()
        fig = plt.figure(figsize=(15, 15))
        ax = fig.add_subplot(1, 1, 1, projection=projection)
        ax.set_extent([
            min_lon - lon_pad, max_lon + lon_pad,
            max(min_lat - lat_pad, -90), min(max_lat + lat_pad, -60)
        ], crs=ccrs.PlateCarree())
    else:
        projection = ccrs.PlateCarree()
        fig = plt.figure(figsize=(15, 12))
        ax = fig.add_subplot(1, 1, 1, projection=projection)
        ax.set_extent([
            min_lon - lon_pad, max_lon + lon_pad,
            min_lat - lat_pad, max_lat + lat_pad
        ], crs=ccrs.PlateCarree())

    # Add map features
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, alpha=0.5)
    ax.add_feature(cfeature.OCEAN, color='lightblue', alpha=0.3)
    ax.add_feature(cfeature.LAND, color='lightgray', alpha=0.5)
    
    # Add ice feature for Antarctic regions
    if avg_lat < -60:
        try:
            ax.add_feature(cfeature.NaturalEarthFeature('physical', 'antarctic_ice_shelves_polys', '50m',
                                                       facecolor='white', alpha=0.8))
        except:
            pass  # Feature might not be available
    
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, alpha=0.5)

    # Plot unique station locations
    if stations.size > 0:
        ax.scatter(stations[:, 0], stations[:, 1], 
                  c='black', marker='^', s=40, 
                  transform=ccrs.PlateCarree(), 
                  label=f'Stations ({len(stations)})', 
                  zorder=5, edgecolors='white', linewidth=1)

    # Plot all valid sources as black circles, no velocity color-coding
    print(f"[DEBUG] sources.shape: {sources.shape}, sources.size: {sources.size}")
    print(f"[DEBUG] stations.shape: {stations.shape}, stations.size: {stations.size}")
    source_count = 0
    ellipse_count = 0
    valid_sources = []
    for idx, src in enumerate(sources):
        if len(src) != 6:
            print(f"[DEBUG] Skipping malformed source at index {idx}: {src}")
            continue
        lat, lon, min_ax, maj_ax, ang, vslow = src
        # Skip invalid data
        if np.isnan([lat, lon, min_ax, maj_ax, ang, vslow]).any() or vslow <= 0:
            print(f"[DEBUG] Skipping invalid source at index {idx}: {src}")
            continue
        print(f"[DEBUG] Valid source {idx}: lat={lat}, lon={lon}, min_ax={min_ax}, maj_ax={maj_ax}, ang={ang}, vslow={vslow}")
        valid_sources.append(src)
        source_count += 1
    print(f"[DEBUG] Valid sources for plotting: {len(valid_sources)}")
    valid_sources = np.array(valid_sources)
    if valid_sources.size > 0:
        print(f"[DEBUG] Plotting {valid_sources.shape[0]} sources as black circles.")
        # Plot source locations as black circles
        scatter = ax.scatter(valid_sources[:, 1], valid_sources[:, 0], 
                           c='black', marker='o', s=60, 
                           transform=ccrs.PlateCarree(), 
                           zorder=6, edgecolors='white', linewidth=0.5)
        # Plot error ellipses
        for src in valid_sources:
            lat, lon, min_ax, maj_ax, ang, vslow = src
            km_to_deg = 1.0 / 111.0  # Rough conversion
            ellipse_width = maj_ax * km_to_deg * 2  # Full width
            ellipse_height = min_ax * km_to_deg * 2  # Full height
            ellipse_width = max(ellipse_width, 0.1)
            ellipse_height = max(ellipse_height, 0.1)
            try:
                ellipse = Ellipse(xy=(lon, lat),
                                width=ellipse_width,
                                height=ellipse_height,
                                angle=ang,
                                transform=ccrs.PlateCarree(),
                                facecolor='none',
                                alpha=1.0,
                                edgecolor='darkorange',
                                linewidth=0.8,
                                zorder=4)
                ax.add_patch(ellipse)
                ellipse_count += 1
            except Exception as e:
                print(f"Warning: Could not add ellipse at ({lat}, {lon}): {e}")

    # Create legend
    legend_elements = []
    if stations.size > 0:
        legend_elements.append(plt.scatter([], [], c='black', marker='^', s=40, 
                                         label=f'Stations ({len(stations)})'))
    if source_count > 0:
        legend_elements.append(plt.scatter([], [], c='black', marker='o', s=60, 
                                         label=f'Sources ({source_count})'))
    if ellipse_count > 0:
        legend_elements.append(plt.Rectangle((0,0),1,1, facecolor='orange', alpha=0.2, 
                                           edgecolor='darkorange', 
                                           label=f'Error Ellipses ({ellipse_count})'))

    if legend_elements:
        ax.legend(handles=legend_elements, loc='upper left', framealpha=0.9, fontsize=10)

    # Set title
    signal_types = {0: 'Infrasound', 1: 'Seismic', 3: 'Surface Wave', 4: 'Surface Wave (Alt)'}
    signal_type = signal_types.get(seismicflag, f'Flag {seismicflag}')
    
    title = f'Antarctic {signal_type} Detections\nSources: {source_count}, Stations: {len(stations) if stations.size > 0 else 0}'
    
    ax.set_title(title, fontsize=14, pad=20)
    
    output_filename = os.path.join(project_folder, f'antarctic_aggregated_map_flag{seismicflag}.png')
    plt.savefig(output_filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Antarctic-focused map saved to {output_filename}")
    print(f"Plotted {source_count} sources, {len(stations) if stations.size > 0 else 0} stations, {ellipse_count} ellipses")

def plot_stationxml(filename, output_png):
    """Plot stations from a StationXML file as black symbols with unfilled ellipses."""
    try:
        from obspy import read_inventory
    except ImportError:
        print("obspy is required to read StationXML files. Please install it with 'pip install obspy'.")
        return
    inv = read_inventory(filename)
    lons = []
    lats = []
    for net in inv:
        for sta in net:
            if sta.longitude is not None and sta.latitude is not None:
                lons.append(sta.longitude)
                lats.append(sta.latitude)
    if not lons:
        print(f"No station locations found in {filename}.")
        return
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)
    avg_lat = np.mean(lats)
    lon_pad = max((max_lon - min_lon) * 0.02, 0.05)
    lat_pad = max((max_lat - min_lat) * 0.02, 0.05)
    if avg_lat < -60:
        projection = ccrs.SouthPolarStereo()
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(1, 1, 1, projection=projection)
        ax.set_extent([
            min_lon - lon_pad, max_lon + lon_pad,
            max(min_lat - lat_pad, -90), min(max_lat + lat_pad, -60)
        ], crs=ccrs.PlateCarree())
    else:
        projection = ccrs.PlateCarree()
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(1, 1, 1, projection=projection)
        ax.set_extent([
            min_lon - lon_pad, max_lon + lon_pad,
            min_lat - lat_pad, max_lat + lat_pad
        ], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, alpha=0.5)
    ax.add_feature(cfeature.OCEAN, color='lightblue', alpha=0.3)
    ax.add_feature(cfeature.LAND, color='lightgray', alpha=0.5)
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, alpha=0.5)
    # Plot stations as black circles
    ax.scatter(lons, lats, c='black', marker='o', s=40, transform=ccrs.PlateCarree(), label='Stations', zorder=5, edgecolors='white', linewidth=1)
    # Plot unfilled ellipses at each station (fixed size for demo)
    from matplotlib.patches import Ellipse
    for lon, lat in zip(lons, lats):
        ellipse = Ellipse(xy=(lon, lat), width=0.2, height=0.1, angle=0, transform=ccrs.PlateCarree(),
                          facecolor='none', edgecolor='black', linewidth=1.2, zorder=4)
        ax.add_patch(ellipse)
    ax.legend(loc='upper left', framealpha=0.9, fontsize=10)
    ax.set_title(f'Stations from {os.path.basename(filename)}', fontsize=14, pad=20)
    plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"StationXML map saved to {output_png}")


def plot_coarse_map(coarse_sources, seismicflag, project_folder):
    """Creates and saves a map of all coarse sources (no stations)."""
    if coarse_sources.size == 0:
        print(f"No coarse locations found for seismicflag {seismicflag}. Cannot generate coarse map.")
        return

    event_lons = coarse_sources[:, 1]
    event_lats = coarse_sources[:, 0]
    min_lon, max_lon = np.min(event_lons), np.max(event_lons)
    min_lat, max_lat = np.min(event_lats), np.max(event_lats)
    avg_lat = np.mean(event_lats)
    # Padding: 2% of range, at least 0.05 deg
    lon_pad = max((max_lon - min_lon) * 0.02, 0.05)
    lat_pad = max((max_lat - min_lat) * 0.02, 0.05)
    if avg_lat < -60:
        projection = ccrs.SouthPolarStereo()
        fig = plt.figure(figsize=(15, 15))
        ax = fig.add_subplot(1, 1, 1, projection=projection)
        ax.set_extent([
            min_lon - lon_pad, max_lon + lon_pad,
            max(min_lat - lat_pad, -90), min(max_lat + lat_pad, -60)
        ], crs=ccrs.PlateCarree())
    else:
        projection = ccrs.PlateCarree()
        fig = plt.figure(figsize=(15, 12))
        ax = fig.add_subplot(1, 1, 1, projection=projection)
        ax.set_extent([
            min_lon - lon_pad, max_lon + lon_pad,
            min_lat - lat_pad, max_lat + lat_pad
        ], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, alpha=0.5)
    ax.add_feature(cfeature.OCEAN, color='lightblue', alpha=0.3)
    ax.add_feature(cfeature.LAND, color='lightgray', alpha=0.5)
    if avg_lat < -60:
        try:
            ax.add_feature(cfeature.NaturalEarthFeature('physical', 'antarctic_ice_shelves_polys', '50m',
                                                       facecolor='white', alpha=0.8))
        except:
            pass
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, alpha=0.5)

    # Calculate velocities from slowness values for color coding
    velocities = []
    valid_sources = []
    for idx, src in enumerate(coarse_sources):
        if len(src) != 6:
            print(f"[DEBUG] Skipping malformed coarse source at index {idx}: {src}")
            continue
        lat, lon, min_ax, maj_ax, ang, vslow = src
        if np.isnan([lat, lon, min_ax, maj_ax, ang, vslow]).any() or vslow <= 0:
            print(f"[DEBUG] Skipping invalid coarse source at index {idx}: {src}")
            continue
        velocity = 1.0 / vslow if vslow > 0 else 0
        velocities.append(velocity)
        valid_sources.append(src)
    velocities = np.array(velocities)
    valid_sources = np.array(valid_sources)
    if velocities.size > 0:
        import matplotlib.cm as cm
        import matplotlib.colors as colors
        cmap = cm.get_cmap('plasma')
        normalize = colors.Normalize(vmin=np.min(velocities), vmax=np.max(velocities))
        scatter = ax.scatter(valid_sources[:, 1], valid_sources[:, 0],
                           c=velocities, cmap=cmap, norm=normalize,
                           marker='o', s=60,
                           transform=ccrs.PlateCarree(),
                           zorder=6, edgecolors='black', linewidth=0.5)
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, pad=0.05)
        cbar.set_label('Velocity (km/s)', rotation=270, labelpad=20, fontsize=12)
        # Plot error ellipses
        ellipse_count = 0
        for src in valid_sources:
            lat, lon, min_ax, maj_ax, ang, vslow = src
            km_to_deg = 1.0 / 111.0
            ellipse_width = maj_ax * km_to_deg * 2
            ellipse_height = min_ax * km_to_deg * 2
            ellipse_width = max(ellipse_width, 0.1)
            ellipse_height = max(ellipse_height, 0.1)
            try:
                ellipse = Ellipse(xy=(lon, lat),
                                width=ellipse_width,
                                height=ellipse_height,
                                angle=ang,
                                transform=ccrs.PlateCarree(),
                                facecolor='orange',
                                alpha=0.2,
                                edgecolor='darkorange',
                                linewidth=0.8,
                                zorder=4)
                ax.add_patch(ellipse)
                ellipse_count += 1
            except Exception as e:
                print(f"Warning: Could not add coarse ellipse at ({lat}, {lon}): {e}")
    else:
        ellipse_count = 0

    # Legend for sources and ellipses
    legend_elements = []
    if velocities.size > 0:
        legend_elements.append(plt.scatter([], [], c='gray', marker='o', s=60,
                                         label=f'Coarse Sources ({len(valid_sources)})'))
    if ellipse_count > 0:
        legend_elements.append(plt.Rectangle((0,0),1,1, facecolor='orange', alpha=0.2,
                                           edgecolor='darkorange',
                                           label=f'Error Ellipses ({ellipse_count})'))
    if legend_elements:
        ax.legend(handles=legend_elements, loc='upper left', framealpha=0.9, fontsize=10)

    signal_types = {0: 'Infrasound', 1: 'Seismic', 3: 'Surface Wave', 4: 'Surface Wave (Alt)'}
    signal_type = signal_types.get(seismicflag, f'Flag {seismicflag}')
    title = f'Antarctic {signal_type} Coarse Detections\nCoarse Sources: {len(valid_sources)}'
    if velocities.size > 0:
        title += f'\nVelocity Range: {np.min(velocities):.2f} - {np.max(velocities):.2f} km/s'
    ax.set_title(title, fontsize=14, pad=20)
    output_filename = os.path.join(project_folder, f'antarctic_coarse_map_flag{seismicflag}.png')
    plt.savefig(output_filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Antarctic coarse map saved to {output_filename}")
    if velocities.size > 0:
        print(f"Coarse velocity statistics: min={np.min(velocities):.2f}, max={np.max(velocities):.2f}, mean={np.mean(velocities):.2f} km/s")
    print(f"Plotted {len(valid_sources)} coarse sources, {ellipse_count} ellipses (no stations)")


def main():

    parser = argparse.ArgumentParser(description="Generate an aggregated plot of source and station locations for a given seismicflag, or plot stations from a StationXML file.")
    parser.add_argument('--project_folder', type=str, required=True, help='Path to the project data folder.')
    parser.add_argument('--seismicflag', type=int, required=True, choices=[0, 1, 3, 4, 5], help='Seismic flag to process.')
    parser.add_argument('--plot_coarse', action='store_true', help='Also generate a map of coarse locations (no stations).')
    parser.add_argument('--stationxml', type=str, default=None, help='Path to the StationXML file. If provided, plot stations from this file instead of text files.')
    parser.add_argument('--output_png', type=str, default='stationxml_map.png', help='Output PNG filename for StationXML plot.')
    args = parser.parse_args()

    # Use StationXML for stations if provided, else use text files
    if args.stationxml:
        try:
            from obspy import read_inventory
        except ImportError:
            print("obspy is required to read StationXML files. Please install it with 'pip install obspy'.")
            return
        inv = read_inventory(args.stationxml)
        stations = []
        for net in inv:
            for sta in net:
                if sta.longitude is not None and sta.latitude is not None:
                    stations.append((sta.longitude, sta.latitude))
        stations = np.array(stations) if stations else np.empty((0, 2))
    else:
        day_folders = get_day_folders(args.project_folder)
        if not day_folders:
            print("No valid day folders found in the project directory.")
            return
        stations = read_station_locations(day_folders, args.seismicflag)

    # Always get sources for plotting
    if not args.stationxml:
        sources = read_source_locations(day_folders, args.seismicflag)
    else:
        # If using stationxml, still need day_folders for sources
        day_folders = get_day_folders(args.project_folder)
        sources = read_source_locations(day_folders, args.seismicflag)

    plot_map(stations, sources, args.seismicflag, args.project_folder)

    if args.plot_coarse:
        coarse_sources = read_coarse_locations(day_folders, args.seismicflag)
        plot_coarse_map(coarse_sources, args.seismicflag, args.project_folder)

# To use StationXML plotting, uncomment and use this instead:
# def main():
#     parser = argparse.ArgumentParser(description="Plot stations from a StationXML file as black symbols with unfilled ellipses.")
#     parser.add_argument('--stationxml', type=str, required=True, help='Path to the StationXML file.')
#     parser.add_argument('--output_png', type=str, default='stationxml_map.png', help='Output PNG filename.')
#     args = parser.parse_args()
#     plot_stationxml(args.stationxml, args.output_png)

if __name__ == "__main__":
    main()
