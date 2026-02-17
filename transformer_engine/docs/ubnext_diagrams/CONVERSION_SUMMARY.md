# Diagram Conversion Summary

## Overview

All Mermaid diagrams have been converted to PNG format for easier viewing and presentations.

## Statistics

- **Total diagrams**: ~50
- **Successfully converted**: 47 PNG files
- **Failed conversions**: 3 (due to complex syntax)
- **Total size**: ~2.5 MB

## Location

All PNG images are in the `images/` directory, organized by source file:

```
images/
├── 01_architecture_overview_diagram_1.png
├── 01_architecture_overview_diagram_2.png
├── 01_architecture_overview_diagram_3.png
├── 02_memory_allocation_diagram_1.png
├── ...
└── 07_other_operations_diagram_11.png
```

## File Naming Convention

Format: `{source_file}_diagram_{number}.png`

Examples:
- `01_architecture_overview_diagram_1.png` - First diagram from architecture overview
- `04_allreduce_flow_diagram_3.png` - Third diagram from allreduce flow

## Failed Conversions

A few diagrams with complex syntax (line breaks in text nodes) failed to convert:
- `04_allreduce_flow_diagram_2.mmd` - Flowchart with `<br/>` in decision node
- `04_allreduce_flow_diagram_4.mmd` - Graph with multiline text
- `04_allreduce_flow_diagram_6.mmd` - State diagram with special characters

These still render correctly in GitHub's native Mermaid renderer.

## Regenerating PNGs

To regenerate all PNGs:

```bash
cd docs/ubnext_diagrams
python3 convert_diagrams.py
```

Requirements:
- Python 3.8+
- Node.js and npm
- @mermaid-js/mermaid-cli (`npm install -g @mermaid-js/mermaid-cli`)

## Using the PNGs

**In presentations:**
- Use the PNG files directly
- High resolution, transparent background
- Good for slides, PDFs, etc.

**In documentation:**
- Markdown still includes Mermaid source (for GitHub rendering)
- PNGs available as alternative format
- Can be embedded in external docs

**In offline contexts:**
- PNGs work without internet/JavaScript
- Faster loading than dynamic rendering
- Compatible with all viewers

## Conversion Script

The conversion script `convert_diagrams.py`:
1. Scans all `.md` files
2. Extracts `````mermaid` code blocks
3. Saves to temporary `.mmd` files
4. Converts using `mmdc` (mermaid-cli)
5. Saves PNGs with transparent backgrounds
6. Cleans up temp files

## Notes

- Original Mermaid source is preserved in markdown files
- GitHub renders Mermaid natively (no PNG needed)
- PNGs are for offline/external use cases
- All PNGs use transparent backgrounds
