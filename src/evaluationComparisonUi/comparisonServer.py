"""
Lightweight HTTP server serving the Submission Comparison UI and REST API.
Built using standard Python libraries with zero external web dependencies.
Follows Clean Code principles and zero underscore naming convention.
"""

import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from comparisonController import ComparisonController
from comparisonService import ComparisonService

projectRoot = Path("/Users/joshan/dev/Phase 1")
dataDirectory = projectRoot / "data"
evaluationCsvPath = dataDirectory / "evaluation.csv"
staticDirectory = projectRoot / "src" / "evaluationComparisonUi"

# Initialize domain services and controllers
comparisonServiceInstance = ComparisonService(evaluationCsvPath)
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
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(jsonBytes)

    def do_OPTIONS(self):
        """Handles CORS preflight requests."""
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        """Routes GET requests to API controllers or static UI assets."""
        parsedUrl = urlparse(self.path)
        pathStr = parsedUrl.path

        if pathStr == "/api/overview":
            resp = comparisonControllerInstance.getDatasetOverview()
            self.sendJsonResponse(resp)
            return

        if pathStr == "/api/submissions":
            resp = comparisonControllerInstance.listAvailableSubmissions()
            self.sendJsonResponse(resp)
            return

        if pathStr == "/api/compare/default":
            defaultSubPath = projectRoot / "src" / "ChoiceAwareEnsembleSolution" / "submission.csv"
            resp = comparisonControllerInstance.compareSubmission(str(defaultSubPath))
            self.sendJsonResponse(resp)
            return

        # Serve static assets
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

    def do_POST(self):
        """Routes POST requests for comparisons and file uploads."""
        parsedUrl = urlparse(self.path)
        pathStr = parsedUrl.path

        contentLength = int(self.headers.get("Content-Length", 0))
        postBody = self.rfile.read(contentLength)

        if pathStr == "/api/compare":
            try:
                payload = json.loads(postBody.decode("utf-8"))
                targetPath = payload.get("filePath", "")
                numSlates = int(payload.get("numSampleSlates", 30))
                resp = comparisonControllerInstance.compareSubmission(targetPath, numSampleSlates=numSlates)
                self.sendJsonResponse(resp)
            except Exception as exc:
                self.sendJsonResponse({"success": False, "error": str(exc)}, statusCode=400)
            return

        if pathStr == "/api/upload":
            try:
                fileNameHeader = self.headers.get("X-File-Name", "uploadedSubmission.csv")
                resp = comparisonControllerInstance.saveAndCompareUploadedCsv(fileNameHeader, postBody)
                self.sendJsonResponse(resp)
            except Exception as exc:
                self.sendJsonResponse({"success": False, "error": str(exc)}, statusCode=400)
            return

        self.sendJsonResponse({"error": f"Endpoint not found: {pathStr}"}, statusCode=404)


def runServer(port: int = 8080):
    """Starts the HTTP server on specified port."""
    serverAddress = ("", port)
    httpd = ThreadingHTTPServer(serverAddress, ComparisonApiHandler)
    print(f"\n========================================================")
    print(f"TechArena 2026 Submission Comparison Suite Server Started")
    print(f"URL: http://localhost:{port}")
    print(f"========================================================\n")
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
