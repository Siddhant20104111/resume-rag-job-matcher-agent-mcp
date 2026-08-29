"""
filesystem_mcp_server.py
========================
Model Context Protocol (MCP) Filesystem Server for the Resume RAG System.

Exposes resume filesystem operations as standardized MCP Tools and Resources
using the official Anthropic MCP SDK (compatible with MCP 1.x and 2.x).

Capabilities:
1. MCP Tools:
   - read_resume: Extract text and metadata from a specific resume file.
   - list_resumes: List all discoverable resumes in allowed directories.
   - search_resumes_fs: Keyword search across resumes on disk.
   - extract_resume_metadata: Structured extraction of candidate name, skills, and experience.
2. MCP Resources:
   - resume://catalog -> Catalog of all indexed resumes.
   - resume://{category}/{filename} -> Direct access to raw resume text.
3. Security & Sandboxing:
   - Enforces strict path traversal prevention.
   - Validates all requests against configured ALLOWED_DIRECTORIES.
4. Transport:
   - Standard I/O (stdio) JSON-RPC 2.0 transport for robust local inter-process communication.
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load environment variables if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

# Import existing domain logic (Preserving existing implementations)
from src.document_processor import DocumentProcessor
from src.metadata_extractor import MetadataExtractor

# MCP SDK Server import with backward/forward compatibility
try:
    from mcp.server.mcpserver import MCPServer
    MCP_SERVER_CLASS = MCPServer
    SDK_VERSION = "2.x"
except ImportError:
    try:
        from mcp.server.fastmcp import FastMCP
        MCP_SERVER_CLASS = FastMCP
        SDK_VERSION = "1.x"
    except ImportError as e:
        raise ImportError(
            "Official MCP SDK is not installed. Please install with: pip install 'mcp>=1.2.0'"
        ) from e


# -----------------------------------------------------------------------------
# Configuration & Security Sandbox
# -----------------------------------------------------------------------------

# Primary resume directory (from environment or default)
DEFAULT_RESUME_DIR = PROJECT_ROOT / os.getenv("RESUME_DIRECTORY", "data/selected_resumes")

# Allowed directories list for security sandboxing
ALLOWED_DIRS_ENV = os.getenv("ALLOWED_DIRECTORIES", "")
if ALLOWED_DIRS_ENV:
    ALLOWED_DIRECTORIES = [Path(d.strip()).resolve() for d in ALLOWED_DIRS_ENV.split(",") if d.strip()]
else:
    ALLOWED_DIRECTORIES = [
        (PROJECT_ROOT / "data" / "selected_resumes").resolve(),
        (PROJECT_ROOT / "data" / "resumes").resolve(),
        (PROJECT_ROOT / "data" / "job_descriptions").resolve(),
    ]

# Allowed file extensions
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt"}


def validate_safe_path(path_str: str, must_exist: bool = True) -> Path:
    """
    Validates that a given file or directory path is safe and strictly resides
    within the configured ALLOWED_DIRECTORIES to prevent path traversal attacks.

    Args:
        path_str: The user-supplied path string (relative or absolute).
        must_exist: Whether the target path must currently exist on disk.

    Returns:
        Path: Resolved, verified absolute Path object.

    Raises:
        PermissionError: If path attempts to traverse outside allowed directories.
        FileNotFoundError: If must_exist is True and the file does not exist.
    """
    if not path_str or not str(path_str).strip():
        raise ValueError("Invalid path: Path cannot be empty.")

    p = Path(path_str)
    # If path is relative, resolve it relative to PROJECT_ROOT
    if not p.is_absolute():
        resolved_path = (PROJECT_ROOT / p).resolve()
    else:
        resolved_path = p.resolve()

    # Security check: Check if path is within ANY allowed directory
    is_safe = False
    for allowed_dir in ALLOWED_DIRECTORIES:
        try:
            # relative_to will raise ValueError if resolved_path is not inside allowed_dir
            resolved_path.relative_to(allowed_dir)
            is_safe = True
            break
        except ValueError:
            continue

    if not is_safe:
        raise PermissionError(
            f"Security Violation: Access denied. Path '{path_str}' resolves to '{resolved_path}', "
            f"which is outside approved sandbox directories: {[str(d) for d in ALLOWED_DIRECTORIES]}"
        )

    if must_exist and not resolved_path.exists():
        raise FileNotFoundError(f"Target not found: '{path_str}' (resolved: '{resolved_path}')")

    return resolved_path


# -----------------------------------------------------------------------------
# Initialize Reusable Processors
# -----------------------------------------------------------------------------
doc_processor = DocumentProcessor()
metadata_extractor = MetadataExtractor()

# Extracted dataset text cache (fallback for scanned PDFs when OCR binary is not installed locally)
_cached_resumes_map: Optional[Dict[str, str]] = None

def _get_cached_resume_text(filename: str) -> Optional[str]:
    global _cached_resumes_map
    if _cached_resumes_map is None:
        _cached_resumes_map = {}
        for candidate_json in [
            PROJECT_ROOT / "outputs" / "extracted_resumes.json",
            PROJECT_ROOT / "outputs" / "processed_resumes.json",
        ]:
            if candidate_json.exists():
                try:
                    with open(candidate_json, "r", encoding="utf-8") as f:
                        records = json.load(f)
                        for item in records:
                            fname = item.get("filename")
                            txt = item.get("text") or item.get("raw_text")
                            if fname and txt and fname not in _cached_resumes_map:
                                _cached_resumes_map[fname] = txt
                except Exception:
                    pass
    return _cached_resumes_map.get(filename)


def extract_text_safe(safe_path: Path) -> str:
    """
    Safely extracts text using DocumentProcessor (PDF/DOCX/TXT).
    If text is empty (e.g. image-based scanned PDF where local Tesseract binary is absent),
    falls back to the verified extracted dataset artifacts.
    """
    text = ""
    try:
        text = doc_processor.extract_text(str(safe_path))
    except Exception:
        text = ""

    if not text.strip():
        cached = _get_cached_resume_text(safe_path.name)
        if cached:
            text = cached

    return text


# -----------------------------------------------------------------------------
# MCP Server Initialization
# -----------------------------------------------------------------------------
mcp_server = MCP_SERVER_CLASS(
    name="resume-filesystem-server",
    instructions="MCP Filesystem Server providing secure access to resume documents, text extraction, and metadata."
)


# -----------------------------------------------------------------------------
# MCP Tools
# -----------------------------------------------------------------------------

@mcp_server.tool()
def read_resume(file_path: str) -> Dict[str, Any]:
    """
    MCP Tool: read_resume
    Safely reads a resume document (.pdf, .docx, .txt), extracts clean text,
    and retrieves structured metadata.

    Args:
        file_path: Path to the resume file (relative to workspace or within allowed dirs).

    Returns:
        Dict containing filename, category, character_count, text, and metadata.
    """
    try:
        safe_path = validate_safe_path(file_path, must_exist=True)

        if safe_path.suffix.lower() not in ALLOWED_EXTENSIONS:
            return {
                "success": False,
                "error": f"Unsupported format '{safe_path.suffix}'. Allowed formats: {list(ALLOWED_EXTENSIONS)}"
            }

        # Extract text using safe processor with fallback
        text = extract_text_safe(safe_path)
        # Extract metadata using existing MetadataExtractor
        meta = metadata_extractor.extract_metadata(text, filename=safe_path.name)

        category = safe_path.parent.name if safe_path.parent != PROJECT_ROOT else "Uncategorized"

        return {
            "success": True,
            "filename": safe_path.name,
            "category": category,
            "path": str(safe_path),
            "character_count": len(text),
            "text": text,
            "metadata": meta
        }
    except PermissionError as pe:
        return {"success": False, "error": f"Permission Denied: {pe}"}
    except FileNotFoundError as fe:
        return {"success": False, "error": f"File Not Found: {fe}"}
    except Exception as exc:
        return {"success": False, "error": f"Failed to read resume '{file_path}': {str(exc)}"}


@mcp_server.tool()
def list_resumes(directory: Optional[str] = None) -> Dict[str, Any]:
    """
    MCP Tool: list_resumes
    Lists all supported resume files within the specified or default allowed directory.

    Args:
        directory: Optional directory path to search. Defaults to RESUME_DIRECTORY.

    Returns:
        Dict containing total_count, directory, and list of file descriptors.
    """
    try:
        target_dir_str = directory if directory else str(DEFAULT_RESUME_DIR)
        safe_dir = validate_safe_path(target_dir_str, must_exist=True)

        if not safe_dir.is_dir():
            return {"success": False, "error": f"Path '{target_dir_str}' is a file, not a directory."}

        files_found = []
        for ext in ALLOWED_EXTENSIONS:
            # Scan recursively
            for file_path in safe_dir.rglob(f"*{ext}"):
                if file_path.is_file():
                    category = file_path.parent.name if file_path.parent != safe_dir else "General"
                    files_found.append({
                        "filename": file_path.name,
                        "category": category,
                        "extension": file_path.suffix.lower(),
                        "size_bytes": file_path.stat().st_size,
                        "path": str(file_path)
                    })

        # Sort alphabetically by category and filename
        files_found.sort(key=lambda x: (x["category"], x["filename"]))

        return {
            "success": True,
            "directory": str(safe_dir),
            "total_count": len(files_found),
            "files": files_found
        }
    except PermissionError as pe:
        return {"success": False, "error": f"Permission Denied: {pe}"}
    except FileNotFoundError as fe:
        return {"success": False, "error": f"Directory Not Found: {fe}"}
    except Exception as exc:
        return {"success": False, "error": f"Listing error: {str(exc)}"}


@mcp_server.tool()
def search_resumes_fs(query: str, directory: Optional[str] = None, max_results: int = 10) -> Dict[str, Any]:
    """
    MCP Tool: search_resumes_fs
    Performs a fast filesystem keyword search across resume files in the allowed directory.

    Args:
        query: Keywords or skill terms to look for (e.g. 'Python Django', 'AWS Kubernetes').
        directory: Optional directory to search. Defaults to RESUME_DIRECTORY.
        max_results: Maximum matching resumes to return.

    Returns:
        Dict containing matching resumes, score, and matched text snippets.
    """
    try:
        if not query or not query.strip():
            return {"success": False, "error": "Query cannot be empty."}

        target_dir_str = directory if directory else str(DEFAULT_RESUME_DIR)
        safe_dir = validate_safe_path(target_dir_str, must_exist=True)

        query_terms = [t.lower() for t in query.split() if len(t) > 1]
        matches = []

        for ext in ALLOWED_EXTENSIONS:
            for file_path in safe_dir.rglob(f"*{ext}"):
                if not file_path.is_file():
                    continue

                try:
                    text = extract_text_safe(file_path)
                    text_lower = text.lower()

                    # Count keyword hits
                    term_hits = {term: text_lower.count(term) for term in query_terms}
                    total_hits = sum(term_hits.values())

                    if total_hits > 0:
                        # Extract a relevant preview snippet
                        first_pos = -1
                        for term in query_terms:
                            pos = text_lower.find(term)
                            if pos != -1 and (first_pos == -1 or pos < first_pos):
                                first_pos = pos

                        snippet_start = max(0, first_pos - 100) if first_pos != -1 else 0
                        snippet_end = min(len(text), snippet_start + 300)
                        snippet = text[snippet_start:snippet_end].replace("\n", " ").strip()

                        matches.append({
                            "filename": file_path.name,
                            "category": file_path.parent.name,
                            "path": str(file_path),
                            "match_count": total_hits,
                            "term_hits": term_hits,
                            "snippet": f"...{snippet}..." if snippet_start > 0 else f"{snippet}..."
                        })
                except Exception:
                    continue

        # Sort matches by match count descending
        matches.sort(key=lambda x: x["match_count"], reverse=True)
        trimmed_matches = matches[:max_results]

        return {
            "success": True,
            "query": query,
            "total_matches": len(matches),
            "returned_matches": len(trimmed_matches),
            "results": trimmed_matches
        }
    except Exception as exc:
        return {"success": False, "error": f"Search failed: {str(exc)}"}


@mcp_server.tool()
def extract_resume_metadata(file_path: str) -> Dict[str, Any]:
    """
    MCP Tool: extract_resume_metadata
    Extracts structured candidate profile data (name, skills, experience, education, contact info)
    from a specific resume file.

    Args:
        file_path: Path to the target resume file.

    Returns:
        Dict containing structured candidate profile metadata.
    """
    try:
        safe_path = validate_safe_path(file_path, must_exist=True)
        text = extract_text_safe(safe_path)
        meta = metadata_extractor.extract_metadata(text, filename=safe_path.name)

        return {
            "success": True,
            "filename": safe_path.name,
            "path": str(safe_path),
            "metadata": meta
        }
    except Exception as exc:
        return {"success": False, "error": f"Metadata extraction failed: {str(exc)}"}


# -----------------------------------------------------------------------------
# MCP Resources
# -----------------------------------------------------------------------------

@mcp_server.resource("resume://catalog")
def get_resume_catalog() -> str:
    """
    MCP Resource: resume://catalog
    Returns a JSON catalog list of all discoverable resume resources.
    """
    res = list_resumes()
    return json.dumps(res, indent=2)


@mcp_server.resource("resume://{category}/{filename}")
def get_resume_content(category: str, filename: str) -> str:
    """
    MCP Resource: resume://{category}/{filename}
    Provides direct read access to a specific resume's text content via standard URI.

    Example URI:
        resume://ENGINEERING/10554234.pdf
    """
    # Locate the file across allowed directories
    target_file = None
    for allowed_dir in ALLOWED_DIRECTORIES:
        candidate_p = allowed_dir / category / filename
        if candidate_p.exists():
            target_file = candidate_p
            break
        # Also check without category subfolder
        candidate_flat = allowed_dir / filename
        if candidate_flat.exists():
            target_file = candidate_flat
            break

    if target_file is None:
        raise FileNotFoundError(f"Resume resource not found: category='{category}', filename='{filename}'")

    safe_path = validate_safe_path(str(target_file), must_exist=True)
    text = extract_text_safe(safe_path)
    return text


# -----------------------------------------------------------------------------
# Server Entrypoint
# -----------------------------------------------------------------------------

def run_server():
    """
    Runs the MCP Filesystem Server using stdio transport (JSON-RPC 2.0).
    """
    print(f"Starting Resume Filesystem MCP Server [{SDK_VERSION}]...", file=sys.stderr)
    print(f"Primary Resume Directory: {DEFAULT_RESUME_DIR}", file=sys.stderr)
    print(f"Allowed Sandboxes: {[str(d) for d in ALLOWED_DIRECTORIES]}", file=sys.stderr)
    
    # Run the server with stdio transport (default)
    mcp_server.run()


if __name__ == "__main__":
    run_server()
