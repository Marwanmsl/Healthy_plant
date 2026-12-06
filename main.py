import sys
import os
import json
import ollama

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QTextEdit,
    QProgressBar,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
)

# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_NAME = "gemma3:4b"
REPORT_PATH = "leaf_disease_report.json"


# ==========================================================
# AI DISEASE ANALYSIS
# ==========================================================

def detect_leaf_disease(image_path):

    if not os.path.isfile(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    prompt = """
You are an AI plant pathology assistant.

Analyze the provided leaf image.

Identify:
1. Plant species, if possible.
2. Visible symptoms.
3. Whether the leaf appears healthy, diseased, or uncertain.
4. The most likely disease, if supported by visible evidence.
5. Possible causes, treatment, and prevention.

Do not invent symptoms or guarantee a diagnosis.
If no symptoms are visible, report the leaf as apparently healthy.
If symptoms exist but the cause is unclear, report the diagnosis as uncertain.

Return a valid JSON object with exactly these fields:

{
    "plant_name": "Unknown",
    "health_status": "Uncertain",
    "disease_name": "Unknown",
    "confidence": "Low",
    "visible_symptoms": [],
    "possible_causes": [],
    "recommended_treatment": [],
    "prevention": [],
    "additional_information_needed": ""
}

Return JSON only, without Markdown code fences.
"""

    try:
        print(f"Connecting to Ollama model: {MODEL_NAME}")

        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_path]
                }
            ],
            format="json",
            stream=False
        )

        # Extract the model response.
        content = response.get("message", {}).get("content", "")

        print("\nRaw Ollama response:")
        print(repr(content))

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                "Ollama returned an empty response. "
                "Check the model and Ollama service."
            )

        # Parse the JSON.
        try:
            result = json.loads(content)

        except json.JSONDecodeError as error:
            raise ValueError(
                f"Ollama returned invalid JSON: {content[:500]}"
            ) from error

        if not isinstance(result, dict):
            raise ValueError(
                "Ollama returned JSON, but it was not an object."
            )

        # Ensure the expected fields exist.
        defaults = {
            "plant_name": "Unknown",
            "health_status": "Uncertain",
            "disease_name": "Unknown",
            "confidence": "Low",
            "visible_symptoms": [],
            "possible_causes": [],
            "recommended_treatment": [],
            "prevention": [],
            "additional_information_needed": ""
        }

        for key, default_value in defaults.items():
            result.setdefault(key, default_value)

        return result

    except ollama.ResponseError as error:
        raise RuntimeError(
            f"Ollama model error: {error}. "
            "Check the model name and whether it supports images."
        ) from error

    except ollama.RequestError as error:
        raise RuntimeError(
            f"Could not connect to Ollama: {error}. "
            "Check that Ollama is running and accessible."
        ) from error


# ==========================================================
# BACKGROUND WORKER
# ==========================================================

class AnalysisWorker(QThread):

    finished_result = pyqtSignal(dict)
    error_result = pyqtSignal(str)

    def __init__(self, image_path):
        super().__init__()
        self.image_path = image_path

    def run(self):

        try:
            result = detect_leaf_disease(self.image_path)
            self.finished_result.emit(result)

        except Exception as error:
            self.error_result.emit(str(error))


# ==========================================================
# MAIN WINDOW
# ==========================================================

class LeafDiseaseApp(QMainWindow):

    def __init__(self):

        super().__init__()

        self.image_path = None
        self.worker = None
        self.last_result = None

        self.setWindowTitle("Leaf Disease AI | Plant Health Analyzer")
        self.resize(1350, 850)
        self.setMinimumSize(950, 650)

        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #10151c;
                color: #e8edf4;
                font-family: Segoe UI;
                font-size: 13px;
            }

            QFrame#Sidebar {
                background-color: #171e27;
                border: 1px solid #273342;
                border-radius: 14px;
            }

            QFrame#Panel {
                background-color: #171e27;
                border: 1px solid #273342;
                border-radius: 14px;
            }

            QLabel#Title {
                font-size: 25px;
                font-weight: bold;
                color: #f4f7fb;
            }

            QLabel#Subtitle {
                color: #9aa9bb;
                font-size: 12px;
            }

            QLabel#SectionTitle {
                font-size: 16px;
                font-weight: bold;
                color: #f4f7fb;
            }

            QLabel#MetricValue {
                font-size: 17px;
                font-weight: bold;
                color: #6ee7a0;
            }

            QLabel#MetricLabel {
                color: #9aa9bb;
                font-size: 11px;
            }

            QLabel#ImagePreview {
                background-color: #0c1117;
                border: 2px dashed #344355;
                border-radius: 12px;
                color: #9aa9bb;
            }

            QPushButton {
                background-color: #263443;
                color: #f4f7fb;
                border: none;
                border-radius: 8px;
                padding: 11px 14px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #34495e;
            }

            QPushButton:disabled {
                background-color: #252d37;
                color: #778494;
            }

            QPushButton#PrimaryButton {
                background-color: #16865b;
            }

            QPushButton#PrimaryButton:hover {
                background-color: #1ba56e;
            }

            QTextEdit {
                background-color: #10151c;
                border: 1px solid #293746;
                border-radius: 8px;
                padding: 8px;
                color: #dce5ef;
                selection-background-color: #16865b;
            }

            QScrollArea {
                border: none;
            }

            QProgressBar {
                background-color: #26313d;
                border: none;
                border-radius: 4px;
                height: 8px;
                text-visible: false;
            }

            QProgressBar::chunk {
                background-color: #24bd7a;
                border-radius: 4px;
            }
        """)

        self.build_ui()

    # ------------------------------------------------------
    # USER INTERFACE
    # ------------------------------------------------------

    def build_ui(self):

        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(16)

        # Header

        header = QHBoxLayout()

        title_layout = QVBoxLayout()

        title = QLabel("Leaf Disease AI")
        title.setObjectName("Title")

        subtitle = QLabel(
            "Plant health analysis powered by Python and Ollama"
        )
        subtitle.setObjectName("Subtitle")

        title_layout.addWidget(title)
        title_layout.addWidget(subtitle)

        header.addLayout(title_layout)
        header.addStretch()

        self.model_label = QLabel(f"MODEL  •  {MODEL_NAME}")
        self.model_label.setStyleSheet("""
            background-color: #1d352c;
            color: #79e6a8;
            border-radius: 8px;
            padding: 10px;
            font-weight: bold;
        """)

        header.addWidget(self.model_label)
        root.addLayout(header)

        # Dashboard body

        body = QHBoxLayout()
        body.setSpacing(16)

        root.addLayout(body, 1)

        # Left panel

        left_panel = QFrame()
        left_panel.setObjectName("Sidebar")
        left_panel.setMinimumWidth(300)
        left_panel.setMaximumWidth(390)

        left = QVBoxLayout(left_panel)
        left.setContentsMargins(16, 16, 16, 16)
        left.setSpacing(12)

        image_title = QLabel("Leaf Image")
        image_title.setObjectName("SectionTitle")

        left.addWidget(image_title)

        self.image_preview = QLabel(
            "No image selected\n\nUpload a leaf image to begin"
        )
        self.image_preview.setObjectName("ImagePreview")
        self.image_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_preview.setMinimumHeight(260)
        self.image_preview.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        left.addWidget(self.image_preview, 1)

        self.file_label = QLabel("Supported: JPG, JPEG, PNG, BMP")
        self.file_label.setObjectName("Subtitle")
        self.file_label.setWordWrap(True)

        left.addWidget(self.file_label)

        self.upload_button = QPushButton("＋  Upload Leaf Image")
        self.upload_button.clicked.connect(self.select_image)

        left.addWidget(self.upload_button)

        self.analyze_button = QPushButton("Analyze Leaf Disease")
        self.analyze_button.setObjectName("PrimaryButton")
        self.analyze_button.clicked.connect(self.start_analysis)
        self.analyze_button.setEnabled(False)

        left.addWidget(self.analyze_button)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.hide()

        left.addWidget(self.progress)

        self.status_label = QLabel("Ready to analyze")
        self.status_label.setObjectName("Subtitle")
        self.status_label.setWordWrap(True)

        left.addWidget(self.status_label)

        self.save_button = QPushButton("Save Analysis Report")
        self.save_button.clicked.connect(self.save_report)
        self.save_button.setEnabled(False)

        left.addWidget(self.save_button)

        body.addWidget(left_panel, 1)

        # Right panel

        right_panel = QFrame()
        right_panel.setObjectName("Panel")

        right = QVBoxLayout(right_panel)
        right.setContentsMargins(18, 18, 18, 18)
        right.setSpacing(14)

        result_title = QLabel("Disease Analysis Results")
        result_title.setObjectName("SectionTitle")

        right.addWidget(result_title)

        # Summary cards

        metrics = QGridLayout()
        metrics.setSpacing(10)

        self.plant_value = self.create_metric(
            metrics, 0, "PLANT IDENTIFICATION", "Not analyzed"
        )

        self.health_value = self.create_metric(
            metrics, 1, "HEALTH STATUS", "Pending"
        )

        self.disease_value = self.create_metric(
            metrics, 2, "DISEASE", "Pending"
        )

        self.confidence_value = self.create_metric(
            metrics, 3, "MODEL CONFIDENCE", "Pending"
        )

        right.addLayout(metrics)

        # Detailed analysis

        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText(
            "Your analysis will appear here.\n\n"
            "Upload a leaf image and click Analyze Leaf Disease."
        )

        right.addWidget(self.details, 1)

        disclaimer = QLabel(
            "AI-generated assessment only. Confirm uncertain diagnoses "
            "with a qualified plant pathology expert."
        )
        disclaimer.setObjectName("Subtitle")
        disclaimer.setWordWrap(True)

        right.addWidget(disclaimer)

        body.addWidget(right_panel, 2)

        # Footer

        footer = QLabel(
            "LEAF DISEASE AI  •  PYTHON  •  PYQT6  •  OLLAMA"
        )
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setObjectName("Subtitle")

        root.addWidget(footer)

    # ------------------------------------------------------
    # METRIC CARDS
    # ------------------------------------------------------

    def create_metric(self, layout, column, label_text, value_text):

        card = QFrame()
        card.setObjectName("Panel")

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 12, 12, 12)

        label = QLabel(label_text)
        label.setObjectName("MetricLabel")

        value = QLabel(value_text)
        value.setObjectName("MetricValue")
        value.setWordWrap(True)
        value.setMinimumHeight(35)

        card_layout.addWidget(label)
        card_layout.addWidget(value)

        layout.addWidget(card, 0, column)

        return value

    # ------------------------------------------------------
    # IMAGE SELECTION
    # ------------------------------------------------------

    def select_image(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Leaf Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )

        if not file_path:
            return

        pixmap = QPixmap(file_path)

        if pixmap.isNull():
            QMessageBox.warning(
                self,
                "Invalid Image",
                "The selected file could not be loaded as an image."
            )
            return

        self.image_path = file_path
        self.last_result = None

        self.show_image_preview()

        self.file_label.setText(os.path.basename(file_path))
        self.status_label.setText("Image loaded. Ready for analysis.")

        self.analyze_button.setEnabled(True)
        self.save_button.setEnabled(False)

        self.plant_value.setText("Not analyzed")
        self.health_value.setText("Pending")
        self.disease_value.setText("Pending")
        self.confidence_value.setText("Pending")

        self.details.clear()

    def show_image_preview(self):

        if not self.image_path:
            return

        pixmap = QPixmap(self.image_path)

        scaled = pixmap.scaled(
            self.image_preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        self.image_preview.setPixmap(scaled)

    def resizeEvent(self, event):

        super().resizeEvent(event)

        if self.image_path:
            self.show_image_preview()

    # ------------------------------------------------------
    # START ANALYSIS
    # ------------------------------------------------------

    def start_analysis(self):

        if not self.image_path:
            QMessageBox.warning(
                self,
                "No Image",
                "Please upload a leaf image first."
            )
            return

        self.analyze_button.setEnabled(False)
        self.upload_button.setEnabled(False)
        self.save_button.setEnabled(False)

        self.progress.setRange(0, 0)
        self.progress.show()

        self.status_label.setText(
            "Analyzing leaf image with Ollama..."
        )

        self.details.setPlainText(
            "AI analysis is running.\n\n"
            "Please wait while the model examines the leaf."
        )

        self.worker = AnalysisWorker(self.image_path)

        self.worker.finished_result.connect(
            self.display_result
        )

        self.worker.error_result.connect(
            self.display_error
        )

        self.worker.finished.connect(
            self.analysis_finished
        )

        self.worker.start()

    # ------------------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------------------

    def display_result(self, result):

        self.last_result = result

        plant = result.get("plant_name", "Unknown")
        health = result.get("health_status", "Uncertain")
        disease = result.get("disease_name", "Unknown")
        confidence = result.get("confidence", "Low")

        self.plant_value.setText(str(plant))
        self.health_value.setText(str(health))
        self.disease_value.setText(str(disease))
        self.confidence_value.setText(str(confidence))

        sections = []

        def add_section(title, items):

            if isinstance(items, str):
                items = [items] if items.strip() else []

            if items:
                sections.append(title)

                for item in items:
                    sections.append(f"  •  {item}")

                sections.append("")

        sections.append("PLANT DISEASE ANALYSIS")
        sections.append("=" * 35)
        sections.append("")

        add_section(
            "VISIBLE SYMPTOMS",
            result.get("visible_symptoms", [])
        )

        add_section(
            "POSSIBLE CAUSES",
            result.get("possible_causes", [])
        )

        add_section(
            "RECOMMENDED TREATMENT",
            result.get("recommended_treatment", [])
        )

        add_section(
            "PREVENTION",
            result.get("prevention", [])
        )

        add_section(
            "ADDITIONAL INFORMATION NEEDED",
            result.get("additional_information_needed", "")
        )

        self.details.setPlainText("\n".join(sections))

        self.status_label.setText(
            "Analysis completed successfully."
        )

        self.save_button.setEnabled(True)

    # ------------------------------------------------------
    # DISPLAY ERRORS
    # ------------------------------------------------------

    def display_error(self, error):

        self.status_label.setText("Analysis failed.")

        self.details.setPlainText(
            "Could not analyze the leaf image.\n\n"
            f"Error details:\n{error}\n\n"
            "Check that Ollama is running, the model exists, "
            "and the selected model supports image input."
        )

    def analysis_finished(self):

        self.progress.hide()
        self.progress.setRange(0, 100)
        self.progress.setValue(100)

        self.analyze_button.setEnabled(
            self.image_path is not None
        )

        self.upload_button.setEnabled(True)

        # Release the worker after its thread finishes.
        self.worker = None

    # ------------------------------------------------------
    # SAVE REPORT
    # ------------------------------------------------------

    def save_report(self):

        if self.last_result is None:
            QMessageBox.information(
                self,
                "No Results",
                "Run an analysis before saving a report."
            )
            return

        output_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Leaf Disease Report",
            REPORT_PATH,
            "JSON Files (*.json)"
        )

        if not output_path:
            return

        if not output_path.lower().endswith(".json"):
            output_path += ".json"

        try:

            with open(
                output_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    self.last_result,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

            QMessageBox.information(
                self,
                "Report Saved",
                f"Report saved successfully:\n{output_path}"
            )

        except OSError as error:

            QMessageBox.critical(
                self,
                "Save Error",
                f"Could not save the report:\n{error}"
            )


# ==========================================================
# APPLICATION ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    app.setFont(QFont("Segoe UI", 10))

    window = LeafDiseaseApp()
    window.show()

    sys.exit(app.exec())