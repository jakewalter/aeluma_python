#!/usr/bin/env python3
"""
Python Code Quality Issues Report for AELUMA
Systematic review of Python-specific problems independent of MATLAB parity
"""

def analyze_python_code_issues():
    """Analyze Python-specific code quality issues"""
    
    issues = []
    
    # ISSUE 1: Bare except clauses
    issues.append({
        'severity': 'HIGH',
        'category': 'ERROR_HANDLING',
        'locations': [
            'AELUMA_driver1.py line 526: except: pass',
            'test_antarctic_plotting.py line 35: except: pass',
            'AELUMA_multiprocessing_driver2.py line 1226: except: pass',
            'debug_binary_read.py line 80: except:',
            'final_plotting.py lines 141, 333: except:',
        ],
        'issue': 'Bare except clauses catch all exceptions including SystemExit and KeyboardInterrupt',
        'problem': '''
    - Catches KeyboardInterrupt (Ctrl+C) and prevents graceful shutdown
    - Catches SystemExit and prevents proper program termination
    - Hides critical errors like MemoryError, KeyboardInterrupt
    - Makes debugging extremely difficult - errors silently swallowed
    - Python best practice: never use bare except
        ''',
        'example_bad': '''
    try:
        some_operation()
    except:  # BAD - catches everything
        pass
        ''',
        'recommended_fix': '''
    try:
        some_operation()
    except Exception as e:  # Catches most errors but not system signals
        logger.warning(f"Operation failed: {e}")
        # Or re-raise if you can't handle it
    except KeyError:  # Be specific when possible
        # Handle specific error
        pass
        ''',
        'urgency': 'HIGH - Replace all bare except with except Exception'
    })
    
    # ISSUE 2: Wildcard imports
    issues.append({
        'severity': 'MEDIUM',
        'category': 'CODE_ORGANIZATION',
        'locations': [
            'AELUMA_driver1.py line 12: from lib import *',
            'AELUMA_multiprocessing_driver2.py line 66: from lib import *',
            'test_aeluma_driver2_plotting.py line 15: from lib import *',
        ],
        'issue': 'Wildcard imports (from lib import *) pollute namespace',
        'problem': '''
    - Makes it unclear where functions come from
    - Can cause unexpected name collisions
    - IDE autocomplete and type checking don't work properly
    - Makes refactoring dangerous
    - Hard to track dependencies
        ''',
        'example': 'from lib import *  # What does this actually import?',
        'recommended_fix': '''
    # Explicit imports
    from lib.maketriads import maketriads
    from lib.triad_taup import triad_taup
    from lib.grid_Search import grid_Search
    # Or import module
    import lib
    lib.maketriads(...)
        ''',
        'urgency': 'MEDIUM - Replace with explicit imports for maintainability'
    })
    
    # ISSUE 3: Excessive debug prints in production code
    issues.append({
        'severity': 'MEDIUM',
        'category': 'CODE_QUALITY',
        'locations': [
            'Found 100+ [DEBUG] print statements across codebase',
            'AELUMA_multiprocessing_driver1.py: ~40 debug prints',
            'lib/read_rawTriads_simple.py: ~15 debug prints',
            'AELUMA_multiprocessing_driver2.py: ~30 debug prints',
        ],
        'issue': 'Excessive print debugging instead of proper logging',
        'problem': '''
    - Clutters output, hard to parse
    - Can't be filtered by level (DEBUG/INFO/WARNING/ERROR)
    - Can't be redirected to files easily
    - Performance impact from excessive printing
    - No timestamps or context
    - Hard to disable for production runs
        ''',
        'recommended_fix': '''
    import logging
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Replace print with:
    logger.debug("Detailed debugging info")
    logger.info("Normal progress updates")
    logger.warning("Something unexpected")
    logger.error("Error occurred")
    
    # Then users can set logging level:
    # --loglevel DEBUG  (see everything)
    # --loglevel INFO   (normal)
    # --loglevel ERROR  (quiet, errors only)
        ''',
        'urgency': 'MEDIUM - Convert to logging module'
    })
    
    # ISSUE 4: Mutable default arguments
    issues.append({
        'severity': 'LOW',
        'category': 'PYTHON_GOTCHAS',
        'issue': 'Potential mutable default argument bugs',
        'problem': '''
    Python mutable defaults are evaluated once at function definition.
    Common bug pattern:
    
    def func(data=[]):  # BAD - default list shared across calls
        data.append(1)
        return data
    
    func()  # [1]
    func()  # [1, 1] - UNEXPECTED!
        ''',
        'search_needed': 'Audit all function signatures for list/dict defaults',
        'recommended_fix': '''
    def func(data=None):  # GOOD
        if data is None:
            data = []
        data.append(1)
        return data
        ''',
        'urgency': 'LOW - Audit and fix if found'
    })
    
    # ISSUE 5: Array indexing without bounds checking
    issues.append({
        'severity': 'MEDIUM',
        'category': 'ROBUSTNESS',
        'locations': [
            'AELUMA_multiprocessing_driver1.py line 606: tridat = datadec[indtri[jtri, :], :].T',
            'Multiple locations accessing array indices without validation',
        ],
        'issue': 'Array indexing without bounds checking',
        'problem': '''
    - IndexError if indices out of bounds
    - -1 indices in indtri can access last element (Python negative indexing)
    - No validation that indices are within valid range
    - Can cause silent data corruption with negative indices
        ''',
        'example': '''
    # If indtri contains -1 (from corruption):
    datadec[indtri[jtri, :], :]  # -1 accesses LAST row, not an error!
        ''',
        'recommended_fix': '''
    # Validate indices before use
    triad_idx = indtri[jtri, :]
    if np.any(triad_idx < 0) or np.any(triad_idx >= datadec.shape[0]):
        logger.warning(f"Invalid triad indices: {triad_idx}")
        continue
    tridat = datadec[triad_idx, :].T
        ''',
        'urgency': 'MEDIUM - Add bounds checking to critical indexing operations'
    })
    
    # ISSUE 6: Float equality comparisons
    issues.append({
        'severity': 'LOW',
        'category': 'NUMERICAL',
        'locations': [
            'AELUMA_multiprocessing_driver1.py line 402: if not (srate / fsenv % 1 == 0)',
            'Various velocity == checks',
        ],
        'issue': 'Direct float equality comparisons',
        'problem': '''
    Floating point arithmetic is not exact:
    0.1 + 0.2 == 0.3  # False in Python!
    
    srate / fsenv % 1 == 0  # May fail due to precision
        ''',
        'recommended_fix': '''
    # Use tolerance-based comparison
    if abs((srate / fsenv) - round(srate / fsenv)) > 1e-9:
        # Not divisible
    
    # Or for near-zero checks:
    if abs(value) < 1e-10:  # Essentially zero
        ''',
        'urgency': 'LOW - Already identified in parity analysis'
    })
    
    # ISSUE 7: Mixed string formatting styles
    issues.append({
        'severity': 'LOW',
        'category': 'CODE_CONSISTENCY',
        'issue': 'Inconsistent string formatting (f-strings, %, format())',
        'problem': '''
    Mix of f-strings, % formatting, and .format() throughout code
    Reduces readability and consistency
        ''',
        'recommended_fix': 'Standardize on f-strings (Python 3.6+) throughout',
        'urgency': 'LOW - Cosmetic but improves consistency'
    })
    
    # ISSUE 8: Type annotations missing
    issues.append({
        'severity': 'LOW',
        'category': 'DOCUMENTATION',
        'issue': 'No type annotations on functions',
        'problem': '''
    - Hard to know what types functions expect/return
    - No static type checking with mypy
    - IDE autocomplete less helpful
        ''',
        'recommended_fix': '''
    def process_single_date(
        date_folder_path: str,
        seismicflag: int,
        makeplots: bool = False
    ) -> dict:
        """Process single date folder.
        
        Args:
            date_folder_path: Path to YYYYMMDD folder
            seismicflag: Detection type (0-5)
            makeplots: Whether to generate plots
            
        Returns:
            Processing results dictionary
        """
        ...
        ''',
        'urgency': 'LOW - Nice to have, not critical'
    })
    
    # ISSUE 9: Hardcoded file paths
    issues.append({
        'severity': 'MEDIUM',
        'category': 'PORTABILITY',
        'locations': [
            'lib/grid_Search.py line 179: /Users/jwalter/aeluma_python/grid_search_debug.png',
            'Hardcoded /tmp paths',
        ],
        'issue': 'Hardcoded absolute paths break portability',
        'problem': '''
    - Won't work on other users' systems
    - Won't work on Windows (different path format)
    - Can't run from different directories
        ''',
        'recommended_fix': '''
    from pathlib import Path
    import tempfile
    
    # Use relative paths
    output_dir = Path(__file__).parent / "output"
    
    # Or use temp directory
    with tempfile.TemporaryDirectory() as tmpdir:
        debug_path = Path(tmpdir) / "grid_search_debug.png"
        ''',
        'urgency': 'MEDIUM - Replace hardcoded paths'
    })
    
    # ISSUE 10: No input validation on command-line arguments
    issues.append({
        'severity': 'MEDIUM',
        'category': 'ROBUSTNESS',
        'issue': 'Minimal validation of command-line arguments',
        'problem': '''
    - seismicflag not validated (what if user passes 99?)
    - Paths not checked for existence before processing
    - No validation of parameter ranges
        ''',
        'recommended_fix': '''
    if seismicflag not in [0, 1, 3, 4, 5]:
        parser.error(f"Invalid seismicflag: {seismicflag}")
    
    if not Path(project_folder).exists():
        parser.error(f"Project folder does not exist: {project_folder}")
        ''',
        'urgency': 'MEDIUM - Add validation to main entry points'
    })
    
    # ISSUE 11: Resource leaks (file handles)
    issues.append({
        'severity': 'MEDIUM',
        'category': 'RESOURCE_MANAGEMENT',
        'issue': 'Potential file handle leaks',
        'problem': '''
    Some file operations may not use context managers
    If exception occurs, file may not be closed properly
        ''',
        'example_bad': '''
    fid = open(filename, 'rb')
    data = fid.read()  # If this raises, file stays open
    fid.close()
        ''',
        'recommended_fix': '''
    with open(filename, 'rb') as fid:
        data = fid.read()  # Guaranteed to close even on exception
        ''',
        'search_needed': 'Audit all file operations for context manager usage',
        'urgency': 'MEDIUM - Audit and fix'
    })
    
    # ISSUE 12: Magic numbers throughout code
    issues.append({
        'severity': 'LOW',
        'category': 'MAINTAINABILITY',
        'issue': 'Magic numbers not defined as named constants',
        'problem': '''
    Numbers like 111.11, 3600, 24, -60, 380.0 appear throughout code
    Hard to understand meaning and purpose
    Hard to change if needed
        ''',
        'recommended_fix': '''
    # At module level
    SECONDS_PER_HOUR = 3600
    HOURS_PER_DAY = 24
    ANTARCTIC_LATITUDE_THRESHOLD = -60.0
    INVALID_AZIMUTH_VALUE = 380.0
    KM_PER_DEGREE = 111.11
    
    # Then use:
    if mean_lat < ANTARCTIC_LATITUDE_THRESHOLD:
        ''',
        'urgency': 'LOW - Improves readability'
    })
    
    # ISSUE 13: Array copy vs view confusion
    issues.append({
        'severity': 'MEDIUM',
        'category': 'NUMPY_GOTCHAS',
        'issue': 'Potential array view vs copy confusion',
        'problem': '''
    NumPy slicing creates views, not copies
    Can cause unexpected data modification
    
    a = array[:]  # View, not copy!
    a[0] = 999    # Modifies original array!
        ''',
        'locations': [
            'AELUMA_multiprocessing_driver1.py: stalats = stalats1.copy() - GOOD',
            'Need to audit other array operations',
        ],
        'recommended_fix': '''
    # Explicit copy when needed
    a = array.copy()  # True copy
    
    # Or use np.array() which copies by default
    a = np.array(original_array)
        ''',
        'urgency': 'MEDIUM - Audit array operations'
    })
    
    return issues


def print_python_issues_report(issues):
    """Print formatted Python issues report"""
    
    print("=" * 80)
    print("AELUMA PYTHON CODE QUALITY ISSUES")
    print("=" * 80)
    print()
    
    # Group by severity
    by_severity = {}
    for issue in issues:
        sev = issue['severity']
        if sev not in by_severity:
            by_severity[sev] = []
        by_severity[sev].append(issue)
    
    # Summary
    print("SUMMARY")
    print("-" * 80)
    for severity in ['HIGH', 'MEDIUM', 'LOW']:
        if severity in by_severity:
            count = len(by_severity[severity])
            print(f"{severity} priority: {count} issues")
    print()
    
    # Details
    for severity in ['HIGH', 'MEDIUM', 'LOW']:
        if severity not in by_severity:
            continue
            
        print(f"\n{severity} PRIORITY ISSUES")
        print("=" * 80)
        
        for i, issue in enumerate(by_severity[severity], 1):
            print(f"\n{i}. {issue['issue']}")
            print(f"   Category: {issue['category']}")
            
            if 'locations' in issue:
                print(f"   Locations:")
                for loc in issue['locations'][:5]:  # Limit display
                    print(f"      - {loc}")
                if len(issue['locations']) > 5:
                    print(f"      ... and {len(issue['locations']) - 5} more")
            
            if 'problem' in issue:
                print(f"\n   Problem:")
                for line in issue['problem'].strip().split('\n'):
                    print(f"      {line}")
            
            if 'example_bad' in issue:
                print(f"\n   Bad Example:")
                for line in issue['example_bad'].strip().split('\n'):
                    print(f"      {line}")
            
            if 'recommended_fix' in issue:
                print(f"\n   Recommended Fix:")
                for line in issue['recommended_fix'].strip().split('\n'):
                    print(f"      {line}")
            
            if 'urgency' in issue:
                print(f"\n   Action: {issue['urgency']}")
            
            print("-" * 80)
    
    # Priority fixes
    print("\n\nIMMEDIATE ACTION ITEMS")
    print("=" * 80)
    print("""
1. CRITICAL ERROR HANDLING FIXES
   - Replace ALL bare except: with except Exception:
   - Add proper exception logging
   - Never catch KeyboardInterrupt or SystemExit
   
   Find and fix:
   grep -r "except:" --include="*.py" .
   
2. REPLACE WILDCARD IMPORTS
   - Change 'from lib import *' to explicit imports
   - Makes dependencies clear and enables better IDE support
   
3. CONVERT TO LOGGING MODULE
   - Replace print("[DEBUG] ...") with logger.debug()
   - Add --loglevel argument to control verbosity
   - Benefits: timestamps, levels, file output, filtering
   
4. ADD BOUNDS CHECKING FOR ARRAY INDEXING
   - Validate all triad indices before use
   - Check for negative indices (Python gotcha)
   - Prevent IndexError and silent data corruption
   
5. FIX HARDCODED PATHS
   - Use Path() for all file operations
   - Use relative paths or make configurable
   - Test on different systems
   
6. INPUT VALIDATION
   - Validate seismicflag values
   - Check file/directory existence
   - Validate parameter ranges
   
7. CODE CLEANUP
   - Remove commented-out code
   - Add docstrings to all functions
   - Consistent string formatting (f-strings)
   - Extract magic numbers to constants
    """)
    
    print("\nQUICK WINS (Low effort, high impact):")
    print("=" * 80)
    print("""
1. Run pylint/flake8:
   pip install pylint flake8
   pylint AELUMA_*.py lib/*.py
   flake8 --max-line-length=120 *.py lib/*.py
   
2. Add .pylintrc with project standards
   
3. Use black for consistent formatting:
   pip install black
   black --line-length 100 *.py lib/*.py
   
4. Add pre-commit hooks to catch issues:
   pip install pre-commit
   # Add .pre-commit-config.yaml with black, flake8
    """)


if __name__ == "__main__":
    from pathlib import Path
    
    issues = analyze_python_code_issues()
    print_python_issues_report(issues)
    
    # Save to file
    output_file = Path("PYTHON_CODE_QUALITY_ISSUES.txt")
    import sys
    original_stdout = sys.stdout
    with output_file.open('w') as f:
        sys.stdout = f
        print_python_issues_report(issues)
    sys.stdout = original_stdout
    
    print(f"\nPython code quality analysis saved to: {output_file}")
