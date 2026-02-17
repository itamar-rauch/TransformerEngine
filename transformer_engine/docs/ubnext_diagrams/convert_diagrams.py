#!/usr/bin/env python3
"""
Convert Mermaid diagrams in markdown files to PNG images.
Keeps both the original mermaid code and adds PNG versions.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

def extract_mermaid_blocks(markdown_content):
    """Extract all mermaid code blocks from markdown content."""
    pattern = r'```mermaid\n(.*?)```'
    matches = re.findall(pattern, markdown_content, re.DOTALL)
    return matches

def convert_markdown_file(md_file):
    """Process a single markdown file and convert its diagrams."""
    print(f"\nProcessing: {md_file}")

    with open(md_file, 'r') as f:
        content = f.read()

    # Extract all mermaid blocks
    mermaid_blocks = extract_mermaid_blocks(content)

    if not mermaid_blocks:
        print(f"  No mermaid diagrams found")
        return 0

    print(f"  Found {len(mermaid_blocks)} diagram(s)")

    # Create images directory next to the markdown file
    md_path = Path(md_file)
    images_dir = md_path.parent / "images"
    images_dir.mkdir(exist_ok=True)

    base_name = md_path.stem
    converted = 0

    for i, mermaid_code in enumerate(mermaid_blocks, 1):
        # Save mermaid code to temp file
        mmd_file = images_dir / f"{base_name}_diagram_{i}.mmd"
        png_file = images_dir / f"{base_name}_diagram_{i}.png"

        with open(mmd_file, 'w') as f:
            f.write(mermaid_code)

        # Convert to PNG using mmdc
        try:
            puppeteer_config = md_path.parent / "puppeteer-config.json"
            result = subprocess.run(
                ['mmdc', '-i', str(mmd_file), '-o', str(png_file), '-b', 'transparent',
                 '-p', str(puppeteer_config)],
                capture_output=True,
                text=True,
                timeout=30
            )

            if result.returncode == 0:
                print(f"    ✓ Created {png_file.name}")
                converted += 1
                # Clean up temp mmd file
                mmd_file.unlink()
            else:
                print(f"    ✗ Failed to convert diagram {i}")
                print(f"      Error: {result.stderr}")
        except subprocess.TimeoutExpired:
            print(f"    ✗ Timeout converting diagram {i}")
        except FileNotFoundError:
            print(f"    ✗ mmdc command not found")
            return 0

    return converted

def main():
    # Get all markdown files except README
    script_dir = Path(__file__).parent
    md_files = sorted(script_dir.glob("*.md"))
    md_files = [f for f in md_files if f.name != "README.md"]

    if not md_files:
        print("No markdown files found")
        return 1

    print(f"Found {len(md_files)} markdown file(s) to process")

    total_converted = 0
    for md_file in md_files:
        converted = convert_markdown_file(md_file)
        total_converted += converted

    print(f"\n{'='*60}")
    print(f"Total: {total_converted} diagram(s) converted to PNG")
    print(f"Images saved to: {script_dir}/images/")
    print(f"{'='*60}")

    return 0

if __name__ == "__main__":
    sys.exit(main())
