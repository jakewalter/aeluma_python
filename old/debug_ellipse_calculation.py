#!/usr/bin/env python3
"""
Debug script to analyze ellipse calculation issues in grid_Search.py

This script demonstrates why EMinAx is often 0 and proposes solutions.
"""

import numpy as np
import matplotlib.pyplot as plt

def analyze_ellipse_calculation(testlon, testlat, title=""):
    """Analyze ellipse calculation for given test points"""
    
    print(f"\n{title}")
    print("="*50)
    print(f"Test points: {len(testlon)} locations")
    print(f"Longitude range: {np.min(testlon):.3f} to {np.max(testlon):.3f}")
    print(f"Latitude range: {np.min(testlat):.3f} to {np.max(testlat):.3f}")
    
    # Grid search best point calculation (as in grid_Search.py)
    bestlon = np.mean(testlon)
    bestlat = np.mean(testlat)
    
    # Calculate deviations
    x1 = testlon - bestlon
    x2 = testlat - bestlat
    
    print(f"Best point: ({bestlat:.3f}, {bestlon:.3f})")
    print(f"Longitude deviations: {x1}")
    print(f"Latitude deviations: {x2}")
    
    # Convert to km (as in grid_Search.py)
    y = 111.111 * np.column_stack([x1 * np.cos(np.radians(bestlat)), x2])
    print(f"Deviations in km: {y}")
    
    # Covariance matrix
    A = y.T @ y / len(testlon)
    print(f"Covariance matrix A:")
    print(A)
    
    # Eigenvalue decomposition
    eigenvalues, eigenvectors = np.linalg.eig(A)
    print(f"Eigenvalues: {eigenvalues}")
    print(f"Condition number: {np.max(eigenvalues) / (np.min(eigenvalues) + 1e-10):.2e}")
    
    # Check for near-singularity
    if np.min(eigenvalues) < 1e-6:
        print("WARNING: Near-singular covariance matrix (eigenvalue ≈ 0)")
    
    # Ellipse axes calculation (as in grid_Search.py)
    maxis = 2 * np.sqrt(np.sort(eigenvalues))
    print(f"Ellipse axes (EMinAx, EMajAx): ({maxis[0]:.3f}, {maxis[1]:.3f}) km")
    
    # Ellipse angle calculation
    ieig = np.argmax(eigenvalues)
    if eigenvectors[1, ieig] != 0:
        ellipsang = np.arctan(eigenvectors[0, ieig] / eigenvectors[1, ieig]) * 180 / np.pi
        print(f"Ellipse angle: {ellipsang:.1f}°")
    else:
        print("WARNING: Cannot calculate ellipse angle (divide by zero)")
    
    return maxis, eigenvalues

def test_cases():
    """Test various scenarios that lead to zero minor axis"""
    
    # Case 1: Collinear points (worst case)
    testlon1 = np.array([-17.0, -17.0, -17.0])
    testlat1 = np.array([-83.0, -83.1, -83.2])
    maxis1, evals1 = analyze_ellipse_calculation(testlon1, testlat1, "Case 1: Perfectly Collinear Points")
    
    # Case 2: Nearly collinear points (realistic case)
    testlon2 = np.array([-17.0, -17.01, -16.99])
    testlat2 = np.array([-83.0, -83.1, -83.2])
    maxis2, evals2 = analyze_ellipse_calculation(testlon2, testlat2, "Case 2: Nearly Collinear Points")
    
    # Case 3: Well-distributed points (ideal case)
    testlon3 = np.array([-17.0, -16.5, -17.5, -16.8, -17.2])
    testlat3 = np.array([-83.0, -82.8, -83.2, -82.7, -83.1])
    maxis3, evals3 = analyze_ellipse_calculation(testlon3, testlat3, "Case 3: Well-Distributed Points")
    
    # Case 4: Single point (extreme case)
    testlon4 = np.array([-17.0])
    testlat4 = np.array([-83.0])
    maxis4, evals4 = analyze_ellipse_calculation(testlon4, testlat4, "Case 4: Single Point")

def proposed_solution():
    """Demonstrate a more robust ellipse calculation"""
    
    print("\n" + "="*60)
    print("PROPOSED SOLUTION: Robust Ellipse Calculation")
    print("="*60)
    
    def robust_ellipse_calculation(testlon, testlat, min_axis_threshold=0.1):
        """
        More robust ellipse calculation that handles degenerate cases
        
        Args:
            testlon, testlat: Grid search result coordinates
            min_axis_threshold: Minimum allowed minor axis (km)
        
        Returns:
            maxis: [minor_axis, major_axis] in km
            ellipsang: Ellipse angle in degrees
            is_degenerate: Flag indicating if original calculation was degenerate
        """
        
        if len(testlon) < 2:
            # Single point - return circular uncertainty
            return np.array([1.0, 1.0]), 0.0, True
        
        # Original calculation
        bestlon = np.mean(testlon)
        bestlat = np.mean(testlat)
        x1 = testlon - bestlon
        x2 = testlat - bestlat
        y = 111.111 * np.column_stack([x1 * np.cos(np.radians(bestlat)), x2])
        A = y.T @ y / len(testlon)
        eigenvalues, eigenvectors = np.linalg.eig(A)
        
        # Check for degeneracy
        min_eigenval = np.min(eigenvalues)
        is_degenerate = min_eigenval < 1e-6
        
        if is_degenerate:
            # Handle degenerate case
            max_eigenval = np.max(eigenvalues)
            if max_eigenval > 0:
                # Use a fraction of the major axis for minor axis
                major_axis = 2 * np.sqrt(max_eigenval)
                minor_axis = max(min_axis_threshold, major_axis * 0.1)
                maxis = np.array([minor_axis, major_axis])
            else:
                # All eigenvalues are zero - return minimum uncertainty
                maxis = np.array([min_axis_threshold, min_axis_threshold])
        else:
            # Normal case
            maxis = 2 * np.sqrt(np.sort(eigenvalues))
        
        # Ellipse angle calculation with protection
        ieig = np.argmax(eigenvalues)
        if eigenvectors[1, ieig] != 0:
            ellipsang = np.arctan(eigenvectors[0, ieig] / eigenvectors[1, ieig]) * 180 / np.pi
        else:
            ellipsang = 90.0  # Default to vertical orientation
        
        return maxis, ellipsang, is_degenerate
    
    # Test the robust method
    test_cases = [
        (np.array([-17.0, -17.0, -17.0]), np.array([-83.0, -83.1, -83.2]), "Collinear"),
        (np.array([-17.0, -17.01, -16.99]), np.array([-83.0, -83.1, -83.2]), "Nearly Collinear"),
        (np.array([-17.0, -16.5, -17.5]), np.array([-83.0, -82.8, -83.2]), "Well-Distributed")
    ]
    
    for testlon, testlat, case_name in test_cases:
        maxis, ellipsang, is_degenerate = robust_ellipse_calculation(testlon, testlat)
        print(f"{case_name:15}: EMinAx={maxis[0]:6.2f}, EMajAx={maxis[1]:6.2f}, Angle={ellipsang:6.1f}°, Degenerate={is_degenerate}")

if __name__ == "__main__":
    print("ELLIPSE CALCULATION ANALYSIS")
    print("=" * 60)
    print("Analyzing why EMinAx is always 0 in AELUMA grid search results")
    
    test_cases()
    proposed_solution()
    
    print("\n" + "="*60)
    print("CONCLUSION:")
    print("- EMinAx = 0 is NOT a bug in the multiprocessing script")
    print("- It's a mathematical consequence of insufficient spatial diversity")
    print("- Small clusters (3-6 points) often result in degenerate covariance")
    print("- The robust solution provides meaningful uncertainty estimates")
    print("="*60)
