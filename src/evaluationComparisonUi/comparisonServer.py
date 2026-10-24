"""
Lightweight HTTP server serving the Submission Evaluator and REST API.
Built using standard Python libraries with zero external web dependencies.
Follows Clean Code principles, Controller-Service separation, and zero underscore naming convention.
"""

import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Tuple
from urllib.parse import parse_qs, urlparse

from comparisonController import ComparisonController
from comparisonService import ComparisonService

projectRoot = Path("/Users/joshan/dev/Phase 1")
dataDirectory = projectRoot / "data"
evaluationCsvPath = dataDirectory / "evaluation.csv"
staticDirectory = projectRoot / "src" / "evaluationComparisonUi"
uploadDirectory = staticDirectory / "uploads"

# Initialize domain services and controllers
comparisonServiceInstance = ComparisonService(evaluationCsvPath, uploadDirectory)
comparisonControllerInstance = ComparisonController(comparisonServiceInstance, projectRoot)


class ComparisonApiHandler(BaseHTTPRequestHandler):
    """
    HTTP request dispatcher routing static assets and REST API endpoints.
    """

    def sendJsonResponse(self, data: dict, statusCode: int = 200):
        """Helper to send formatted JSON HTTP response."""
        jsonBytes = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(statusCode)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(jsonBytes)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-File-Name, X-Preset-Key")
        self.end_headers()
        self.wfile.write(jsonBytes)

    def do_OPTIONS(self):
        """Handles CORS preflight requests."""
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-File-Name, X-Preset-Key")
        self.end_headers()

    def do_GET(self):
        """Routes GET requests to API controllers or static UI assets."""
        parsedUrl = urlparse(self.path)
        pathStr = parsedUrl.path
        queryParams = parse_qs(parsedUrl.query)

        if pathStr == "/api/submissions":
            resp = comparisonControllerInstance.getSubmissionsList()
            self.sendJsonResponse(resp)
            return

        if pathStr == "/api/presets":
            resp = comparisonControllerInstance.getPresetSolutionsList()
            self.sendJsonResponse(resp)
            return

        if pathStr == "/api/download":
            subId = queryParams.get("id", [""])[0]
            filePath = comparisonControllerInstance.getDownloadPath(subId)
            if filePath and filePath.exists():
                fileBytes = filePath.read_bytes()
                mimeType, unusedEncoding = mimetypes.guess_type(str(filePath))
                if mimeType is None:
                    mimeType = "application/zip" if str(filePath).endswith(".zip") else "text/csv"

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mimeType)
                self.send_header("Content-Disposition", f'attachment; filename="{filePath.name}"')
                self.send_header("Content-Length", str(len(fileBytes)))
                self.end_headers()
                self.wfile.write(fileBytes)
                return
            else:
                self.sendJsonResponse({"error": "File not found"}, statusCode=404)
                return

        # Serve static HTML assets
        if pathStr in ["", "/", "/index.html"]:
            htmlFile = staticDirectory / "index.html"
            if htmlFile.exists():
                content = htmlFile.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

        # Fallback 404
        self.sendJsonResponse({"error": f"Path not found: {pathStr}"}, statusCode=404)

    def parseMultipartBody(self, bodyBytes: bytes, contentType: str) -> Tuple[bytes, str]:
        """Extracts file bytes and filename from multipart/form-data request."""
        boundary = None
        for part in contentType.split(";"):
            part = part.strip()
            if part.startswith("boundary="):
                boundary = part.split("=", 1)[1].strip('"').encode("utf-8")
                break
        if not boundary:
            return bodyBytes, "submission.csv"

        delimiter = b"--" + boundary
        sections = bodyBytes.split(delimiter)
        for sec in sections:
            if b"Content-Disposition" in sec and b'filename="' in sec:
                parts = sec.split(b"\r\n\r\n", 1)
                if len(parts) == 2:
                    headersPart, fileData = parts
                    fileData = fileData.rstrip(b"\r\n")
                    fileName = "submission.csv"
                    for line in headersPart.decode("latin1", errors="ignore").split("\r\n"):
                        if "filename=" in line:
                            fileName = line.split('filename="', 1)[1].split('"', 1)[0]
                    return fileData, fileName
        return bodyBytes, "submission.csv"

    def do_POST(self):
        """Routes POST requests for file uploads and scoring."""
        parsedUrl = urlparse(self.path)
        pathStr = parsedUrl.path

        contentLength = int(self.headers.get("Content-Length", 0))
        postBody = self.rfile.read(contentLength)

        if pathStr == "/api/submissions":
            try:
                contentType = self.headers.get("Content-Type", "")
                fileNameHeader = self.headers.get("X-File-Name", "")

                if "multipart/form-data" in contentType:
                    fileBytes, extractedFileName = self.parseMultipartBody(postBody, contentType)
                    fileName = fileNameHeader or extractedFileName or "submission.csv"
                else:
                    fileBytes = postBody
                    fileName = fileNameHeader or "submission.csv"

                resp = comparisonControllerInstance.submitFile(fileName, fileBytes)
                self.sendJsonResponse(resp)
            except Exception as exc:
                self.sendJsonResponse({"success": False, "error": str(exc)}, statusCode=400)
            return

        if pathStr == "/api/presets/load":
            try:
                presetKey = self.headers.get("X-Preset-Key", "")
                if not presetKey and postBody:
                    parsedJson = json.loads(postBody.decode("utf-8"))
                    presetKey = parsedJson.get("presetKey", "")
                resp = comparisonControllerInstance.loadPresetSubmission(presetKey)
                self.sendJsonResponse(resp)
            except Exception as exc:
                self.sendJsonResponse({"success": False, "error": str(exc)}, statusCode=400)
            return

        self.sendJsonResponse({"error": f"Endpoint not found: {pathStr}"}, statusCode=404)


def runServer(port: int = 8080):
    """Starts the HTTP server on specified port."""
    serverAddress = ("", port)
    httpd = ThreadingHTTPServer(serverAddress, ComparisonApiHandler)
    print("\n========================================================")
    print("TechArena 2026 Phase 1 Submission Evaluator Service")
    print(f"URL: http://localhost:{port}")
    print("Evaluation criteria strictly loaded from INSTRUCTIONS.md")
    print("========================================================\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.server_close()


if __name__ == "__main__":
    targetPort = 8080
    if len(sys.argv) > 1:
        try:
            targetPort = int(sys.argv[1])
        except ValueError:
            pass
    runServer(targetPort)
