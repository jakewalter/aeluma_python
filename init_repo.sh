#!/bin/bash
# AELUMA Repository Initialization Script

echo "🌍 Initializing AELUMA Repository..."

# Initialize git repository if not already done
if [ ! -d ".git" ]; then
    echo "📁 Initializing Git repository..."
    git init
    echo "✅ Git repository initialized"
else
    echo "📁 Git repository already exists"
fi

# Create .gitignore if it doesn't exist
if [ ! -f ".gitignore" ]; then
    echo "📝 Creating .gitignore..."
    cat > .gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg
MANIFEST

# Data files (large binary files)
*/triadsraw_*.out
*/SourceLocs_*.txt
*/StationLocs_*.txt  
*/CoarseLocations_*.txt

# Generated plots
*.png
*.jpg

# Documentation builds
docs/_build/

# Keep important documentation and license files
!AELUMA_license.txt
!Jiang_license.txt
!NotesOnCodeAndUsage.pdf
*.tmp
*.log
.DS_Store
Thumbs.db

# IDE
.vscode/
.idea/
*.swp
*.swo

# Environment
.env
.venv
env/
venv/
ENV/
env.bak/
venv.bak/

# Jupyter
.ipynb_checkpoints

# Documentation builds
docs/_build/
EOF
    echo "✅ .gitignore created"
else
    echo "📝 .gitignore already exists"
fi

# Add files to git
echo "➕ Adding files to git..."
git add README.md
git add PARAMETER_REFERENCE.md
git add AELUMA_multiprocessing_driver1.py
git add AELUMA_multiprocessing_driver2.py
git add lib/
git add .gitignore
git add init_repo.sh
git add AELUMA_license.txt
git add Jiang_license.txt 2>/dev/null || echo "⚠️  Jiang_license.txt not found - add manually if available"
git add NotesOnCodeAndUsage.pdf 2>/dev/null || echo "⚠️  NotesOnCodeAndUsage.pdf not found - add manually if available"

# Check git status
echo "📊 Git status:"
git status

echo ""
echo "🎉 Repository initialization complete!"
echo ""
echo "📋 Next steps:"
echo "1. Review the files to be committed:"
echo "   git status"
echo ""
echo "2. Make initial commit:"
echo "   git commit -m 'Initial commit: AELUMA multiprocessing system'"
echo ""
echo "3. Add remote repository:"
echo "   git remote add origin https://github.com/username/aeluma_python.git"
echo ""
echo "4. Push to remote:"
echo "   git branch -M main"
echo "   git push -u origin main"
echo ""
echo "📖 Documentation:"
echo "   - README.md: Main project documentation"
echo "   - PARAMETER_REFERENCE.md: Detailed parameter guide"
echo "   - AELUMA_license.txt: Original MATLAB package license"
echo "   - Jiang_license.txt: Additional component license (if available)"
echo "   - NotesOnCodeAndUsage.pdf: Original documentation (if available)"
echo ""
echo "🚀 Ready for development!"
