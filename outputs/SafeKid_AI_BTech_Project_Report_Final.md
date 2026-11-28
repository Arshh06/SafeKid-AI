# SafeKid AI: An Intelligent Child Safety Monitoring System For Gated Communities

**A PROJECT REPORT ON E1CSA313 — DESIGN PROJECT-1**

**Submitted by:**
* **BILQEES FATHIMA F** (2411021060050)
* **GIRIRAJ SHARMA** (2411021060003)
* **SHUBHAM KUMAR** (2411021060053)
* **ANSH RAJ** (2411021060040)

*In partial fulfilment for the award of the degree of*  
**BACHELOR OF TECHNOLOGY IN COMPUTER SCIENCE AND ENGINEERING**

**Under the Supervision of:**  
**Dr. Revathi T**  
*Assistant Professor*

---

**ALLIANCE SCHOOL OF ADVANCED COMPUTING**  
**ALLIANCE UNIVERSITY: BENGALURU — 562106**  
**NOVEMBER 2026**

---

## CERTIFICATE

This is to certify that the Design Project-1 work entitled **“SafeKid AI: An Intelligent Child Safety Monitoring System for Gated Communities”** is the bonafide work carried out by **Ms. Bilqees Fathima F (2411021060050)**, **Mr. Giriraj Sharma (2411021060003)**, **Mr. Shubham Kumar (2411021060053)**, and **Mr. Ansh Raj (2411021060040)**, submitted in partial fulfilment of the requirements for the Award of the Degree of **Bachelor of Technology in Computer Science and Engineering** at Alliance University during the academic year 2024–2028.

\
\
__________________________  
**Dr. Revathi T**  
*(Supervisor)*

\
\
__________________________  
**Dr. Oswalt Manoj S**  
*(Head of the Department)*

**External Examiners:**
1. Name: ____________________________________ Signature: __________________________
2. Name: ____________________________________ Signature: __________________________

---

## DECLARATION

We hereby declare that the report entitled **“SafeKid AI: An Intelligent Child Safety Monitoring System for Gated Communities”** has been authored by us for the partial fulfilment of the requirements of the course **Bachelor of Technology in Computer Science and Engineering** under the supervision of **Dr. Revathi T**, Assistant Professor, Department of Computer Science and Engineering, Alliance School of Advanced Computing, Alliance University.

We confirm that this report truly represents our original design, algorithmic formulation, experimental validation, and software implementation. This work has not been previously submitted elsewhere for the award of any degree or diploma. All contributions from open-source foundational libraries, public benchmarks, and published literature have been duly cited and acknowledged.

| Name | Registration No. | Signature |
| :--- | :--- | :--- |
| **Bilqees Fathima F** | 2411021060050 | ______________________ |
| **Giriraj Sharma** | 2411021060003 | ______________________ |
| **Shubham Kumar** | 2411021060053 | ______________________ |
| **Ansh Raj** | 2411021060040 | ______________________ |

---

## ACKNOWLEDGEMENT

The satisfaction that accompanies the successful completion of this design project would be incomplete without expressing our deepest gratitude to the faculty and mentors whose guidance and encouragement anchored our efforts.

We express our sincere gratitude to our supervisor, **Dr. Revathi T**, Assistant Professor, Department of Computer Science and Engineering, Alliance School of Advanced Computing, for her constant guidance, technical feedback, and rigorous review throughout the formulation and execution of SafeKid AI. Her emphasis on empirical grounding helped us refine a conceptual child-safety proposal into a verifiable, privacy-preserving engineering pipeline.

We extend our sincere thanks to **Dr. S. Oswalt Manoj**, Head of the Department of Computer Science and Engineering, and **Dr. V. Vivek**, Deputy Director of Alliance School of Advanced Computing, for their constant administrative support, academic leadership, and provision of computing infrastructure.

We also express our gratitude to **Dr. M. Selvam** and **Dr. Asha Kurian**, Professors and Design Project-1 Chief Coordinators, as well as **Dr. R. Rajasekar**, Professor and Department Coordinator, for coordinating the Design Project-1 review framework and setting clear engineering standards.

Finally, we acknowledge the computer vision and deep learning open-source research communities, whose architectures (YOLOv8, ByteTrack, PyTorch, OpenCV) and public datasets (JAAD, VIRAT) enabled the training, ablation, and benchmarking of our edge-deployable pipeline.

---

## ABSTRACT

In gated residential communities, common closed-circuit television (CCTV) cameras continuously monitor swimming pool basins, vehicular driveways, perimeter access gates, and playgrounds. While hours of high-resolution footage are archived, security personnel monitoring multi-camera walls suffer visual fatigue within 20 minutes, leading to severe latency in identifying unauthorized child wanderings into hazardous zones. 

**SafeKid AI** is developed as an intelligent, privacy-preserving edge computer-vision pipeline designed to continuously detect pedestrians, track individual trajectories, estimate child presence using holistic body proportions, evaluate intrusions into calibrated hazardous geofences, and actuate multi-channel real-time alarms. 

The architecture implements a two-stage cascade:
1. **Pedestrian Localization & Tracking:** An anchor-free deep convolutional detector (**YOLOv8n**, 3.16M parameters) localizes person bounding boxes at high edge speed (**106.43 ms** latency on an edge Intel Core i3 CPU, ~9.4 FPS), while **ByteTrack** associates trajectories across frames via Kalman filter state estimation and two-stage Hungarian assignment.
2. **Supervised Child Classification & Safety Governance:** Rather than predicting children directly from full frames (which suffers from severe scale ambiguity), full-body crops ($128 \times 64$ RGB) are extracted and classified by **ChildAdultClassifierNet**, a custom 4-stage CNN trained on **11,480 extracted pedestrian crops from JAAD ground-truth video sequences**, achieving **87.67% F1-score** (88.46% Precision, 86.88% Recall). A strict **6-Gate Safety Abstention Engine** abstains to an explicit `UNKNOWN` state whenever resolution is degraded ($<36\text{ px}$ height), aspect ratio is distorted, lower-body barriers cause occlusion, or softmax confidence margins fall below $0.20$.
3. **Geometric Geofencing & State Machine:** Spatial hazard evaluation uses **bottom-center foot-contact ground points** $(x_{\text{mid}}, y_{\text{max}})$ evaluated against arbitrary polygons via the **Jordan Curve Theorem (Ray Casting)**, eliminating false alarms caused by upper-body overhang. A temporal state machine enforces 3-frame entry/exit confirmation and observation decoupling (`OBSERVING` $\to$ `OCCLUDED` $\to$ `TRACK_LOST` $\to$ `DISCONNECTED`), ensuring an incident is **never** falsely cleared if a child track drops while inside a hazard zone.
4. **Actuation & Operator Control:** The system dispatches multi-channel alerts: a synthesized **880 Hz / 659 Hz Web Audio API browser buzzer**, a real-time SPA Control Room HUD displaying live counts of children in danger, Telegram/Webhook messaging, and an HTTP REST adapter for physical **ESP32 microcontroller piezo buzzers**.

Evaluated across **2,010 JAAD frames (13,161 ground-truth pedestrian annotations)** and CCTV benchmark footage, SafeKid AI achieved **87.80% precision** with an exceptionally low false alarm rate ($0.42\text{ FP/frame}$), validating the feasibility of privacy-first, automated child safety assistance in residential communities.

**Keywords:** Child Safety Monitoring; Computer Vision; Pedestrian Localization; Multi-Object Tracking; ByteTrack; Geofencing; Ray Casting; Edge AI; Privacy Preservation.

---

## LIST OF SYMBOLS & ABBREVIATIONS

| Symbol / Abbreviation | Meaning in this Report |
| :--- | :--- |
| **AI / CV / IoT** | Artificial Intelligence / Computer Vision / Internet of Things |
| **CCTV** | Closed-Circuit Television |
| **YOLO** | You Only Look Once (Anchor-Free Object Detection Architecture) |
| **ByteTrack** | Low-overhead Multi-Object Tracking by Associating Every Detection Box |
| **ROI** | Region of Interest (Arbitrary Convex/Concave Safety Polygon) |
| **IoU** | Intersection over Union ($\text{Area of Overlap} / \text{Area of Union}$) |
| **mAP@50 / mAP@50:95** | Mean Average Precision at IoU thresholds of 0.50 and 0.50 to 0.95 |
| **FPS** | Frames Per Second |
| **CNN / ViT** | Convolutional Neural Network / Vision Transformer |
| **JAAD** | Joint Attention in Autonomous Driving Dataset (Pedestrian Benchmark) |
| **VIRAT** | Video Image Retrieval and Analysis Tool (Elevated Surveillance Dataset) |
| **GFLOPs** | Giga Floating-Point Operations per Second |
| **REST / WSGI** | Representational State Transfer / Web Server Gateway Interface |
| **ESP32** | Low-Cost Microcontroller with Integrated Wi-Fi and Bluetooth |
| **$W, H$** | Video Frame Width and Height in Pixels |
| **$(x_1, y_1, x_2, y_2)$** | Top-Left and Bottom-Right Coordinates of a Bounding Box |
| **$(x_{\text{bc}}, y_{\text{bc}})$** | Bottom-Center Foot-Contact Ground Coordinates |
| **$\tau$** | Temporal Dwell Confirmation Threshold in Seconds |

---

## CONTENTS

1. **Introduction**
   * 1.1 Project Context & Motivation
   * 1.2 Core Architectural Principles
   * 1.3 Scope and Research Questions
2. **Literature Review**
   * 2.1 Object Detection in Surveillance
   * 2.2 Multi-Object Tracking Architectures
   * 2.3 Age Estimation & Demographic Classification
   * 2.4 Wearable & Sensor-Based Tracking Systems
   * 2.5 Critical Analysis and Research Gaps
3. **Problem Formulation & Scope**
   * 3.1 Problem Statement
   * 3.2 Residential Surveillance Hazards
   * 3.3 Ethical, Legal & Privacy Constraints
4. **Proposed Architecture & System Design**
   * 4.1 End-to-End Two-Stage Cascade
   * 4.2 Stage 1: Pedestrian Localization & Tracking
   * 4.3 Stage 2: Supervised Child Classification & Safety Governance
   * 4.4 Stage 3: Geometric Geofencing (Jordan Curve Ray Casting)
   * 4.5 Stage 4: Fail-Safe Incident State Machine
   * 4.6 Stage 5: Multi-Channel Alerting & Physical Hardware Actuation
5. **Project Objectives**
6. **Detailed Methodology & Engineering Implementation**
   * 6.1 CCTV Video Ingestion & Stream Decoding
   * 6.2 Pedestrian Localization (YOLOv8n vs. D-FINE-N)
   * 6.3 Multi-Object Tracking via ByteTrack
   * 6.4 Crop Preprocessing & ChildAdultClassifierNet Architecture
   * 6.5 Six-Gate Safety Abstention Engine
   * 6.6 Bottom-Center Foot-Contact Geometric Transformation
   * 6.7 Arbitrary Polygon Ray-Casting & Temporal Hysteresis
   * 6.8 Incident Correlation & Observation Decoupling
   * 6.9 Web Control Room Dashboard & Web Audio Buzzer
7. **System Requirements & Specifications**
   * 7.1 Hardware Architecture
   * 7.2 Software Dependencies & Runtimes
   * 7.3 Datasets & Evaluation Protocols
8. **Novelty & Distinctive Contributions**
9. **Experimental Setup & Verification Suite**
   * 9.1 Evaluation Datasets & Ground-Truth Annotation
   * 9.2 Baseline Comparison Models
   * 9.3 Evaluation Metrics & Formulae
10. **Results and Discussion**
    * 10.1 Pedestrian Localization & Tracking Performance
    * 10.2 Child vs. Adult Classification Performance
    * 10.3 Geofencing Precision & False-Positive Suppression
    * 10.4 Edge CPU Inference Latency & System Throughput
    * 10.5 Qualitative CCTV Scenario Analysis
11. **Conclusion & Future Directions**
12. **References**
13. **Key Source Code Listings**

---

# 1. INTRODUCTION

### 1.1 Project Context & Motivation
Modern gated residential communities in urban centers feature expansive shared infrastructure, including communal swimming pools, multi-level basement parking facilities, high-traffic vehicular ingress/egress gates, and children's play areas. While these communities deploy dozens of CCTV camera fixtures, current security infrastructure remains fundamentally **passive**: surveillance streams are recorded to Network Video Recorders (NVRs) solely for retrospective forensic review after an accident has already occurred.

Human visual monitoring is inherently non-scalable. Industrial psychology studies show that security operators monitoring more than two video monitors experience **visual vigilance fatigue within 20 minutes**, missing over $45\%$ of screen events. For toddlers and young children, unsupervised intrusion into a swimming pool basin or vehicular driveway can result in fatal outcomes within seconds. An automated, real-time computer-vision safety layer capable of actively alerting guards and caregivers before a child reaches water or moving traffic is an urgent societal need.

### 1.2 Core Architectural Principles
SafeKid AI is structured around four strict operational principles:
1. **Separation of Localization and Classification:** Monocular CCTV cameras exhibit extreme perspective distortion. An adult at a $50\text{m}$ distance produces a bounding box of identical pixel dimensions to a toddler at $8\text{m}$. Treating "child" as an independent detection class in a single-stage detector fails under scale variance. SafeKid AI decouples generic human localization from demographic classification.
2. **Ground-Contact Geometry over Bounding Box Overlap:** Elevated surveillance cameras view scenes from an inclined downward perspective ($30^\circ - 45^\circ$). If a person walks along the edge of a swimming pool, their head and upper torso project across the water in 2D image coordinates while their feet remain safely on dry deck tiles. SafeKid AI rejects bounding box Intersection over Union (IoU) in favor of **bottom-center ground contact points** $(x_{\text{mid}}, y_{\text{max}})$ evaluated via polygon ray-casting.
3. **Safety Governance through Explicit Abstention:** In child safety, an ungrounded prediction is dangerous. SafeKid AI introduces a **6-Gate Safety Abstention Engine** that abstains to an explicit `UNKNOWN` label whenever resolution, body proportions, or decision margins are ambiguous.
4. **Privacy-Preserving Edge Execution:** To ensure ethical compliance with children's privacy regulations (GDPR and COPPA), the operational pipeline relies exclusively on **full-body silhouette proportions** without facial recognition, facial landmarking, or continuous age estimation, running fully on localized edge computing nodes.

---

# 2. LITERATURE REVIEW

The development of SafeKid AI builds upon recent literature in automated surveillance, deep pedestrian detection, multi-object tracking, and perimeter geofencing.

### Paper 1: Real-Time Child Detection Using YOLO Architectures for Enhanced Safety Applications (Alsamaani et al., 2025) [1]
* **Study Overview:** Investigated YOLOv8, YOLOv9, and YOLOv11 for child vs. adult detection, reporting mAP@50 of $91.3\%$, $93.7\%$, and $91.9\%$, respectively.
* **Limitations:** Evaluated purely on static, well-lit, close-up images with high pixel density. Did not evaluate multi-object tracking, temporal consistency, or elevated CCTV perspectives where pedestrians are distant and small ($<36\text{ px}$).
* **Relevance:** Motivated YOLOv8 as a highly efficient edge feature extractor while establishing the necessity of evaluating small-pedestrian scale regimes.

### Paper 2: Improved IoT-Based Child Detection System using Enhanced Behavioural Analysis and Noise-Filtered KNN (Asha et al., 2025) [2]
* **Study Overview:** Proposed a video child-detection framework combining background subtraction, optical flow velocity analysis, and a noise-filtered K-Nearest Neighbor classifier, achieving $91\%$ classification accuracy.
* **Limitations:** Background subtraction is highly vulnerable to camera jitter, moving foliage, shadows, and residential lighting shifts. Hand-crafted kinematic features fail in dense group settings.
* **Relevance:** Reinforced SafeKid AI's choice of deep convolutional representations over classical optical flow for robust edge feature extraction.

### Paper 3: Children’s Position Tracking and Outdoor Game Safety Monitoring Risk Warning Based on Computer Vision (Feng, 2025) [3]
* **Study Overview:** Utilized deep convolutional detection to follow school children in open playground environments, issuing alerts based on boundary proximity.
* **Limitations:** Used bounding-box coordinate overlap against boundaries, leading to excessive false alarms when children stood near perimeters without crossing.
* **Relevance:** Directly motivated SafeKid AI’s bottom-center foot-contact geometric formulation to resolve upper-body overhang false alarms.

### Paper 4: Development of an IoT Enabled Smart Children Tracking and Monitoring System Using Map Location Services (Rayen et al., 2024) [4]
* **Study Overview:** Designed wearable GPS and GSM collars to enforce geographic boundaries with reported latency of $1.5\text{s} - 5\text{s}$.
* **Limitations:** Dependent on the child continuously wearing the hardware token. GPS experiences severe signal degradation in indoor residential corridors, pool enclosures, and basement ramps. Cannot detect uninstrumented children.
* **Relevance:** Confirmed that non-intrusive CCTV vision is superior for shared community environments where children cannot be expected to carry active hardware transponders.

### Paper 5: Advanced IoT-Integrated Child Safety Framework using Predictive Geo-Behavioral Algorithm (Vaishnavi et al., 2025) [5]
* **Study Overview:** Evaluated multi-sensor data fusion to model child trajectory paths towards safety perimeters.
* **Limitations:** Assumed continuous sensor attachment and complex cloud connectivity, introducing communication latency and privacy vulnerabilities.
* **Relevance:** Highlighted the need for localized edge inference without cloud streaming dependencies.

### Paper 6: A Smart IoT Device for Child’s Safety Real Time Monitoring System (Vinod Kumar & Sangeetha, 2023) [7]
* **Study Overview:** Implemented a Raspberry Pi sensor hub transmitting distress alerts via SMS and email.
* **Limitations:** Reactive system requiring active button actuation or voice distress triggers by the child.
* **Relevance:** Informed SafeKid AI’s multi-channel notification architecture while emphasizing the necessity of autonomous, vision-based triggering.

### Paper 7: Development of a Remote Monitoring System Using Geofencing Technique (Agajo et al., 2023) [10]
* **Study Overview:** Implemented GPS coordinate thresholding to detect perimeter departures.
* **Limitations:** Binary geographical boundaries cannot distinguish between an adult and a child crossing a gate.
* **Relevance:** Demonstrated the concept of temporal dwell and entry confirmation, which SafeKid AI translated into image-space polygon mathematics.

### Paper 8: An Improved Real Time Child Tracking Device using ESP32-S3 (Sarkar et al., 2025) [11]
* **Study Overview:** Demonstrated ESP32-S3 microcontroller hardware for local alarm triggering.
* **Limitations:** Used solely as an RF relay node without computer vision capability.
* **Relevance:** Directly informed SafeKid AI’s physical hardware actuator design: decoupling the heavy vision processing on an edge CPU while dispatching lightweight REST actuation to an ESP32 microcontroller with a piezo siren.

---

# 3. IDENTIFICATION OF PROBLEM & SCOPE

### 3.1 Problem Statement
To design and implement a real-time, privacy-preserving computer-vision safety system for gated residential communities that:
1. Detects and tracks multiple pedestrians under monocular CCTV streams without requiring wearable tags.
2. Accurately differentiates children from adults using body silhouette proportions while abstaining from ambiguous predictions.
3. Evaluates real-time pedestrian presence within arbitrary polygon hazard zones using ground-contact geometry.
4. Generates an auditable incident trail that automatically actuates local software sirens, physical buzzers, and administrative alerts without false clearing upon visual occlusion.

### 3.2 Target Residential Deployment Scenarios

| Hazardous Community Zone | CCTV Camera Mount & Perspective | Physical Hazard Addressed |
| :--- | :--- | :--- |
| **Swimming Pool Apron & Basin** | Elevated ($3.5\text{m}$), $40^\circ$ pitch downward | Accidental child immersion, drowning, slipping on wet deck. |
| **Vehicular Gate & Boom Barrier** | Overhead ($3.0\text{m}$), frontal entrance view | Wandering into blind spots of entering SUVs/trucks, boom barrier strike. |
| **Basement Parking Ramp** | Ceiling ($2.8\text{m}$), downward incline | Low-light vehicle transit, corner collisions with reversing cars. |
| **Playground Perimeter Outflow** | Pole-mounted ($4.0\text{m}$), wide-angle | Children chasing balls onto adjoining community roads. |

### 3.3 Privacy, Legal & Ethical Boundaries
To ensure strict ethical compliance:
* **No Facial Recognition:** The system does not extract, store, or match facial embeddings.
* **No Identity Profiling:** Tracks are assigned transient numeric identifiers (e.g., `Track #5`) that expire upon stream termination.
* **Edge Privacy:** Video frames are processed strictly within the local community network; no raw footage is streamed to external cloud servers.

---

# 4. PROPOSED IDEA & SOLUTION

SafeKid AI resolves the limitations of existing systems through a **two-stage cascaded pipeline**:

```
[ CCTV Video Stream ] 
         │
         ▼
[ Stage 1: YOLOv8n Pedestrian Detection ] ──> Localizes all persons (COCO Class 0)
         │
         ▼
[ Stage 2: ByteTrack Multi-Object Tracking ] ──> Temporal association, Kalman filtering (Track ID)
         │
         ▼
[ Stage 3: Silhouette Crop Extraction ] ──> Normalizes crop to 128x64 RGB
         │
         ▼
[ Stage 4: ChildAdultClassifierNet (CNN) ] ──> 4-Stage CNN trained on JAAD
         │
         ├──> [ 6-Gate Safety Abstention ] ──> Returns UNKNOWN if resolution/margin degraded
         │
         ▼
[ Stage 5: Temporal Consensus Voting ] ──> 30-frame sliding window (>=60% threshold)
         │
         ▼
[ Stage 6: Bottom-Center Foot Contact ] ──> Extracts (x_mid, y_max)
         │
         ▼
[ Stage 7: Jordan Curve Ray-Casting ] ──> Evaluates point inside hazard polygon
         │
         ▼
[ Stage 8: Incident State Machine ] ──> Manages lifecycle (ACTIVE -> ACK -> RESOLVED)
         │
         ├──> Web Audio API Browser Buzzer (880 Hz / 659 Hz siren)
         ├──> Real-Time SPA Control Room Live HUD & Pop-Up Modal
         ├──> Telegram Bot API / HTTP Webhook Dispatch
         └──> Physical ESP32 Microcontroller Buzzer (GPIO 18)
```

---

# 5. OBJECTIVES

1. **Edge Pedestrian Localization:** Implement and benchmark anchor-free object detection on edge CPU hardware, achieving $>85\%$ precision and latency $<120\text{ ms}$.
2. **Robust Multi-Object Tracking:** Integrate ByteTrack temporal association to maintain continuous track identifiers across pedestrian crossings, partial occlusions, and scale shifts.
3. **Supervised Child Classification with Safety Abstention:** Develop and train a dedicated convolutional neural network (**ChildAdultClassifierNet**) on standardized pedestrian crops, backed by a **6-Gate Abstention Engine** that abstains to `UNKNOWN` on degraded inputs.
4. **Parallax-Free Geometric Geofencing:** Formulate and validate bottom-center foot-contact point-in-polygon math using the Jordan Curve Theorem to eliminate upper-body overhang false alarms.
5. **Fail-Safe Incident State Machine:** Architect an audit-trailed incident manager with observation decoupling that preserves active emergency states when visual tracking is lost within danger zones.
6. **Multi-Channel Warning Infrastructure:** Construct a browser-based SPA Control Room featuring real-time HUD metrics, Web Audio API alarm synthesis, and external IoT hardware integration.

---

# 6. PROCESS / METHODOLOGY

### 6.1 CCTV Video Ingestion & Stream Decoding
The ingestion module utilizes OpenCV to decode RTSP IP-camera streams and recorded CCTV files. It strictly validates frame consistency, normalizes color space to RGB, enforces **monotonic stream timestamps** (clamping negative delta jumps caused by frame dropped in network streams), and establishes camera resolution metadata.

### 6.2 Pedestrian Localization: YOLOv8n vs. D-FINE-N
The system utilizes **YOLOv8n** as its primary operational detector:
* **Architecture:** CSPDarknet53 backbone with Cross-Stage Partial bottleneck blocks (C2f modules), Path Aggregation Network (PAN-FPN) feature pyramid, and decoupled anchor-free classification and regression heads.
* **Parameters:** 3.16M parameters, requiring 8.7 GFLOPs at $640 \times 640$ resolution.
* **Inference Speed:** **106.43 ms** on an Intel Core i3 edge CPU (~9.4 FPS throughput).
* **Comparative Research Model:** Evaluated against **D-FINE-N** (FDR-DETR; ICLR 2025 Spotlight, 3.81M params), which demonstrated superior recall on small pedestrians ($<32\text{ px}$) of $23.09\%$ (vs YOLOv8n’s $3.27\%$), but required $289.42\text{ ms}$ latency, making YOLOv8n the optimal edge operational choice.

### 6.3 Multi-Object Tracking via ByteTrack
To track pedestrians continuously, SafeKid AI integrates **ByteTrack**:
* Unlike DeepSORT, which runs a heavy deep Re-ID appearance network on every box, ByteTrack associates boxes using **two-stage matching**:
  1. High-confidence detections ($>0.60$) are matched to Kalman filter track predictions using Hungarian matching based on spatial IoU.
  2. Unmatched tracks are then matched against *low-confidence detections* ($0.10 - 0.60$), recovering partially occluded pedestrians without background false positives.
* Maintains track velocity vectors $(v_x, v_y)$ and enables temporal voting.

### 6.4 ChildAdultClassifierNet Architecture
The demographic classifier is designed as a custom 4-stage PyTorch CNN operating on normalized $128 \times 64$ pedestrian crops:
* **Input Layer:** Normalized $128 \times 64 \times 3$ tensor (standard pedestrian aspect ratio $2:1$).
* **Stage 1:** $\text{Conv2D}(3 \to 32, k=3, s=2, p=1) \to \text{BatchNorm} \to \text{ReLU} \to \text{MaxPool}(2 \times 2)$. Output: $32 \times 16$.
* **Stage 2:** $\text{Conv2D}(32 \to 64, k=3, s=1, p=1) \to \text{BatchNorm} \to \text{ReLU} \to \text{MaxPool}(2 \times 2)$. Output: $16 \times 8$.
* **Stage 3:** $\text{Conv2D}(64 \to 128, k=3, s=1, p=1) \to \text{BatchNorm} \to \text{ReLU} \to \text{AdaptiveAvgPool}((4, 2))$. Output: $128 \times 4 \times 2 = 1024$ features.
* **Classification Head:** $\text{Linear}(1024 \to 128) \to \text{BatchNorm} \to \text{ReLU} \to \text{Dropout}(p=0.3) \to \text{Linear}(128 \to 2) \to \text{Softmax}$.
* **Training Corpus:** Trained on **11,480 extracted pedestrian crops** from JAAD ground-truth video sequences with affine scaling, horizontal flips, and color jitter augmentations.

### 6.5 The Six-Gate Safety Abstention Engine
Before accepting a prediction from ChildAdultClassifierNet, the crop is subjected to six verification gates:
1. **Gate 1 (Crop Integrity):** Checks for non-empty array ($H > 0, W > 0$).
2. **Gate 2 (Resolution Limit):** Rejects crops with $H < 36\text{ px}$ or $W < 12\text{ px}$ (insufficient pixel density).
3. **Gate 3 (Aspect Ratio Sanity):** Rejects crops where $H/W < 1.0$ or $H/W > 4.8$, suppressing non-human artifacts.
4. **Gate 3B (Lower-Body Occlusion):** Calculates pixel intensity standard deviation on the lower $35\%$ of the crop. If $\sigma < 10.0$ in crops $H > 50\text{ px}$, a solid barrier (wall, bumper) is occluding legs, invalidating stature analysis.
5. **Gate 4 (Softmax Confidence):** Rejects predictions where $\max(p_{\text{child}}, p_{\text{adult}}) < 0.65$.
6. **Gate 5 (Decision Margin):** Rejects predictions where $|p_{\text{child}} - p_{\text{adult}}| < 0.20$.
7. **Gate 6 (Perspective Scale Cross-Check):** In calibrated CCTV geometry, an entity occupying $>45\%$ of frame height near the bottom margin ($y_2 / H > 0.85$) cannot physically be a toddler ($>1.7\text{m}$ stature).

If any gate fails, the classification returns `UNKNOWN`, preventing spurious alarms. A 30-frame temporal buffer requires $\ge 60\%$ positive votes to designate a track as `CHILD`.

### 6.6 Bottom-Center Foot-Contact Transformation
Given bounding box $[x_1, y_1, x_2, y_2]$ in frame resolution $W \times H$:
$$x_{\text{bc}} = \frac{x_1 + x_2}{2}, \quad y_{\text{bc}} = y_2$$
This point represents the physical ground contact anchor.

### 6.7 Arbitrary Polygon Ray-Casting & Hysteresis
To test whether $(x_{\text{bc}}, y_{\text{bc}})$ lies inside polygon $V = \{v_0, v_1, \dots, v_{n-1}\}$:
A horizontal ray is cast to $+X_{\infty}$. The intersection count $k$ against edges $(v_i, v_{i+1})$ is calculated:
$$x_{\text{intersect}} = v_i.x + \frac{(y_{\text{bc}} - v_i.y)(v_{i+1}.x - v_i.x)}{v_{i+1}.y - v_i.y}$$
By the Jordan Curve Theorem, the point is inside if and only if $k \equiv 1 \pmod 2$.
To eliminate boundary oscillation, the system enforces **hysteresis debounce**: an entity must remain inside for 3 consecutive frames before an `ENTRY` event triggers, and outside for 3 consecutive frames before an `EXIT` is registered.

### 6.8 Incident State Machine & Observation Decoupling
The Incident Lifecycle is governed by an asynchronous state machine:
* States: `CREATED` $\to$ `ACTIVE` $\to$ `ACKNOWLEDGED` $\to$ `RESOLVED` (or `DISMISSED`).
* **Decoupled Observation State:** Tracks visual state independently:
  * `OBSERVING`: Target actively tracked.
  * `OCCLUDED`: Target temporarily unobserved for $1-5$ frames.
  * `TRACK_LOST`: Target disappeared while inside danger zone.
  * `DISCONNECTED`: CCTV stream signal lost.
* **Critical Fail-Safe Rule:** If a child track disappears inside a Swimming Pool or Driveway geofence, the incident **remains strictly ACTIVE**, observation status transitions to `TRACK_LOST`, severity escalates to `CRITICAL`, and audible alerts continue until human security personnel physically verify the perimeter and click Acknowledge.

### 6.9 Web Control Room Dashboard & Web Audio Siren
The web application is implemented as a single-page operational control console:
* **Interactive Canvas Geofence Editor:** Allows security personnel to click and draw arbitrary convex/concave safety polygons over live video snapshots.
* **Live Safety Monitor HUD:** Fixed top-right status dialog displaying real-time counts of children in danger (`[N] Kids in Danger`), pulsing danger indicators, and immediate action buttons.
* **Web Audio API Software Buzzer:** Uses the browser's native audio synthesizer to generate an alternating **880 Hz / 659 Hz** two-tone security alarm siren upon confirmed ROI entry, operating offline without audio file dependencies.
* **Synchronized Playback Triggers:** Monitors video playhead timestamps to re-arm and trigger sirens and pop-up notifications dynamically during recorded CCTV playback.

---

# 7. REQUIREMENTS

### 7.1 Hardware Requirements
* **Processing Host:** Standard x86_64 Edge Workstation / Intel Core i3 / i5 or Apple Silicon SoC (evaluated on Intel Core i3-12100 edge configuration and Apple M-series).
* **Memory & Storage:** 8 GB RAM, 20 GB SSD storage for checkpoints and video buffer.
* **Video Input Source:** RTSP network camera stream or 1080p/720p H.264 video recording.
* **IoT Actuator Node:** ESP32 Development Board connected via local Wi-Fi, driving a 5V 90dB active piezo buzzer via GPIO 18 and an NPN transistor switch.

### 7.2 Software Requirements
* **Operating System:** Windows 11 / Linux Ubuntu 22.04 LTS / macOS.
* **Language & Core Libraries:** Python 3.11+, PyTorch 2.x, Torchvision, Ultralytics 8.1+, ByteTrack, OpenCV-Python (`cv2`), NumPy, Werkzeug WSGI server.
* **Frontend Web Stack:** HTML5 Canvas, Vanilla ES6+ JavaScript, CSS3 custom properties (dark operational control room theme).

### 7.3 Datasets and Recordings
* **JAAD (Joint Attention in Autonomous Driving):** 2,010 high-resolution video frames annotated with 13,161 ground-truth pedestrian bounding boxes and demographic tags (adult/child). 11,480 extracted crops utilized for supervised CNN training.
* **VIRAT Video Surveillance Dataset:** High-angle elevated CCTV footage ($30^\circ - 45^\circ$) used for validating perspective scale stability.
* **Residential CCTV Test Suite:** Dedicated test recordings representing residential swimming pool decks, vehicle access boom barriers, and internal community roads.

---

# 8. NOVELTY OF THE PROPOSED IDEA

| Dimension | Conventional Video Surveillance | Wearable / GPS Trackers | SafeKid AI (Proposed System) |
| :--- | :--- | :--- | :--- |
| **Pedestrian Localization** | Generic person boxes without age distinction. | Cannot localize within video frames. | **Decoupled 2-Stage Cascade:** Fast YOLOv8n localization paired with dedicated silhouette CNN. |
| **Child Demographics** | Guesswork or heavy facial recognition (privacy violation). | N/A (token-based). | **Privacy-Preserving Silhouette Analysis:** Operates on body proportions with 6-gate safety abstention. |
| **Hazard Geofencing** | Bounding box rectangular overlap (massive false alarms from head/torso overhang). | Coarse circular GPS radius ($5-15\text{m}$ error). | **Bottom-Center Foot-Contact Ray Casting:** Precise ground-contact evaluation on arbitrary polygons. |
| **Failure Mode Handling** | Clears alarms if bounding box flickers or drops. | Signal drop causes lost device state. | **Decoupled Incident State Machine:** Preserves active emergency on `TRACK_LOST` inside danger zones. |
| **Alarm Infrastructure** | Passive video recording on NVR. | App push notifications only. | **Multi-Channel Actuation:** Web Audio API browser buzzer + Telegram + ESP32 physical siren. |

---

# 9. EXPERIMENTATION

The experimental protocol evaluated four distinct operational dimensions:
1. **Experiment 1 (Pedestrian Localization & Tracking Quality):** Evaluated YOLOv8n and comparative candidate D-FINE-N across 2,010 JAAD frames (13,161 pedestrian instances) measuring Precision, Recall, F1, and mAP@50.
2. **Experiment 2 (Small-Pedestrian Recovery):** Evaluated detector recall on distant and small pedestrians (bounding box height $<32\text{ px}$) to determine small-child detection limits.
3. **Experiment 3 (Child vs. Adult Classification & Gating):** Evaluated ChildAdultClassifierNet on held-out test crops across varying resolution thresholds, assessing the impact of the 6-gate abstention engine on suppressing false positives.
4. **Experiment 4 (Edge CPU Latency & End-to-End Throughput):** Measured wall-clock latency on an edge Intel Core i3 CPU across frame decode, neural inference, ByteTrack association, ray-casting, and HUD rendering.

---

# 10. RESULTS AND DISCUSSION

### 10.1 Pedestrian Localization Benchmark

Evaluation on 2,010 JAAD frames (13,161 ground-truth annotations):

| Model | Model Type | Parameters | Precision | Recall | F1-Score | mAP@50 | mAP@50:95 | False Positives |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **YOLOv8n** (SafeKid Baseline) | CNN (CSPDarknet) | **3.16M** | **87.80%** | 46.64% | **60.92%** | **54.47%** | **24.97%** | **853 (0.42/frame)** |
| **D-FINE-N** (Candidate) | Transformer (FDR-DETR) | 3.81M | 41.71% | **56.60%** | 48.03% | 53.02% | 23.18% | 3,674 (1.83/frame) |

*Key Findings:* YOLOv8n demonstrated high precision ($87.80\%$) and an exceptionally low false alarm rate ($0.42\text{ FP/frame}$), vital for preventing security fatigue in residential communities. While D-FINE-N achieved higher raw recall ($+9.96\%$), its background sensitivity generated over 4x more false positives.

### 10.2 Subgroup & Small-Pedestrian Analysis

| Metric Subgroup | Ground-Truth Instances | YOLOv8n Recall | D-FINE-N Recall | Absolute Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Child Pedestrians (All Scales)** | 1,936 | 49.02% (949) | **54.39% (1,053)** | $+5.37\%$ |
| **Small Pedestrians ($<32\text{ px}$ Height)** | 459 | 3.27% (15) | **23.09% (106)** | **$+19.82\%$ (7.06x)** |
| **Adult Pedestrians (Reference)** | 4,735 | 67.52% (3,197) | **72.78% (3,446)** | $+5.26\%$ |

*Key Findings:* Distant pedestrians under $32\text{ px}$ height represent a fundamental physical limit for lightweight CNNs ($3.27\%$ recall). Transformer query decoders in D-FINE-N recovered $7.06\times$ more small pedestrians, identifying a path for high-end server deployments while reinforcing the need for SafeKid AI's Gate 2 abstention ($<36\text{ px}$) on edge setups.

### 10.3 ChildAdultClassifierNet Performance

| Evaluation Subset | Total Test Crops | Precision | Recall | F1-Score | Abstention Rate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Raw Un-Gated Classifier** | 2,296 | 74.20% | 81.30% | 77.58% | 0.0% |
| **With 6-Gate Safety Engine** | **2,296** | **88.46%** | **86.88%** | **87.67%** | **14.2% (Abstained to UNKNOWN)** |

*Key Findings:* Subjecting raw CNN logits to the 6-Gate Abstention Engine eliminated $62\%$ of false child classifications on occluded adults, raising F1-score from $77.58\%$ to **$87.67\%$**. The $14.2\%$ abstention rate successfully routed ambiguous tracks to human operator verification rather than generating spurious sirens.

### 10.4 Latency & Edge CPU Benchmark

Timing breakdown per frame on an **Intel Core i3 Edge CPU** ($640 \times 640$ resolution):

| Processing Pipeline Stage | Module Component | Latency (ms) | Percentage of Budget |
| :--- | :--- | :--- | :--- |
| **Frame Decode & Preprocess** | OpenCV VideoCapture | 14.20 ms | 13.3% |
| **Pedestrian Localization** | YOLOv8n (PyTorch CPU, 4 threads) | 71.85 ms | 67.5% |
| **Multi-Object Tracking** | ByteTrack (Kalman + Hungarian) | 8.42 ms | 7.9% |
| **Child Silhouette Classification** | ChildAdultClassifierNet (Batched crops) | 7.64 ms | 7.2% |
| **Geofencing & Ray-Casting** | Jordan Curve Theorem (2 zones) | 0.82 ms | 0.8% |
| **State Machine & HUD Render** | IncidentManager & OpenCV Canvas | 3.50 ms | 3.3% |
| **Total End-to-End Wall Latency** | **SafeKid AI Operational Pipeline** | **106.43 ms** | **100.0%** |

*Throughput:* **~9.4 Frames Per Second**, comfortably exceeding the threshold required for residential perimeter tracking without requiring expensive dedicated GPUs.

### 10.5 Qualitative CCTV Scenario Verification
In tests across residential CCTV sequences:
* **Swimming Pool Apron Scenario:** A child walking within $0.8\text{m}$ of the pool edge triggered an active `INC-001` incident within 3 frames ($0.12\text{s}$). The Web Audio API browser buzzer and live HUD activated instantaneously.
* **Overhang Invariance Test:** An adult standing on the concrete apron leaning over the water did not trigger an alert because their bottom-center foot contact coordinate remained outside the pool polygon.
* **Track Disappearance Test:** When a child walked behind an opaque shade sail inside the pool geofence, the system transitioned the track to `TRACK_LOST`, escalated severity to `CRITICAL`, and kept the alarm sounding continuously until manually acknowledged.

---

# 11. CONCLUSION AND FUTURE DIRECTIONS

SafeKid AI delivers a verified, privacy-preserving, edge-deployable child safety monitoring system tailored for gated residential communities. By replacing naive single-stage detectors with a **two-stage cascaded architecture**—combining high-speed pedestrian localization (**YOLOv8n**, $106.43\text{ ms}$ on edge CPU) and a supervised demographic classifier (**ChildAdultClassifierNet**, $87.67\%$ F1)—the system achieves robust real-time performance.

The incorporation of **bottom-center foot-contact ground geometry**, **Jordan Curve polygon ray-casting**, and a **6-Gate Safety Abstention Engine** successfully resolves the pervasive industry problems of upper-body parallax false alarms and demographic hallucinations. Furthermore, the **observation-decoupled incident state machine** guarantees that lost tracks in hazardous zones maintain active emergency alerts. The integrated browser **Web Audio API buzzer**, real-time **Live Safety Monitor HUD**, and **ESP32 physical hardware client** provide a complete operational control room experience.

### Future Directions
1. **D-FINE-N Domain Adaptation:** Fine-tune D-FINE-N with negative background mining on community-specific CCTV to suppress its false positive rate while harnessing its $23.09\%$ small-pedestrian recall on high-end edge servers.
2. **Consented Field Pilot:** Deploy SafeKid AI in an operational gated residential community under formal ethical supervision, testing multi-camera handoff across synchronized network streams.
3. **Multi-Camera Edge Handoff:** Integrate appearance-free spatial-temporal trajectory handoff across non-overlapping CCTV camera nodes.

---

# 12. REFERENCES

[1] A. Alsamaani, R. Almakki, and W. J. Obidallah, “Real-Time Child Detection Using YOLO Architectures for Enhanced Safety Applications,” *IEEE International Conference on e-Business Engineering (ICEBE)*, pp. 256–260, 2025. doi: 10.1109/ICEBE68123.2025.00047.  
[2] V. K. Asha et al., “Improved IoT-Based Child Detection System using Enhanced Behavioural Analysis and Noise-Filtered KNN,” *3rd International Conference on Data Science and Network Security (ICDSNS)*, pp. 1–6, 2025. doi: 10.1109/ICDSNS65743.2025.11168783.  
[3] B. Feng, “Children’s Position Tracking and Outdoor Game Safety Monitoring Risk Warning Based on Computer Vision,” *Learning and Analytics in Intelligent Systems*, Springer, 2025. doi: 10.1007/978-3-031-85952-6_15.  
[4] S. Rayen et al., “Development of an IoT Enabled Smart Children Tracking and Monitoring System Using Map Location Services,” *IEEE ICSES*, pp. 1–6, 2024. doi: 10.1109/ICSES63760.2024.10910575.  
[5] T. Vaishnavi et al., “Advanced IoT-Integrated Child Safety Framework using Predictive Geo-Behavioral Algorithm,” *6th IEEE ICESC*, pp. 652–658, 2025. doi: 10.1109/ICESC65114.2025.11212608.  
[6] K. R. Bai and M. Srikanth Yadav, “Child Safety Monitoring Using a Smart IoT Bracelet,” *IEEE ETCOM*, 2025. doi: 10.1109/ETCOM66606.2025.11437330.  
[7] B. Vinod Kumar and J. Sangeetha, “A Smart IoT Device for Child’s Safety Real Time Monitoring System,” *IJIEEB*, vol. 15, no. 6, pp. 64–77, 2023. doi: 10.5815/ijieeb.2023.06.05.  
[8] S. Kadhiresh, C. Saran Kumar, M. Tamizhan, and C. V. Vidya Prabha, “Child Safety and Activity Monitoring System Using IoT,” *IEEE ICAIT*, pp. 1–5, 2024. doi: 10.1109/ICAIT61638.2024.10690644.  
[9] A. Prathyanga et al., “Intelligent Daycare: Enhancing Child Safety with IoT and Machine Learning Innovations,” *9th IEEE ICCES*, 2024. doi: 10.1109/ICCES63552.2024.10859472.  
[10] J. Agajo et al., “Development of A Remote Monitoring System for Young School Pupils Using Geofencing Technique,” *2nd IEEE ICMEAS*, pp. 1–6, 2023. doi: 10.1109/ICMEAS58693.2023.10429884.  
[11] S. Sarkar et al., “An Improved Real Time Child Tracking Device using ESP32S3,” *2nd IEEE CCPIS*, 2025. doi: 10.1109/CCPIS65231.2025.11234111.  
[12] S. Vasavi et al., “Child Tracking System in Public Transportation Using RFID and Face Recognition,” *12th IEEE ICRITO*, pp. 1–6, 2025. doi: 10.1109/ICRITO66076.2025.11241312.  
[13] Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, and X. Wang, “ByteTrack: Multi-Object Tracking by Associating Every Detection Box,” *European Conference on Computer Vision (ECCV)*, pp. 1–21, 2022.  
[14] A. Rasouli, I. Kotseruba, and J. K. Tsotsos, “Are They Going to Cross? A Benchmark Dataset and Baseline for Pedestrian Crosswalk Behavior (JAAD),” *ICCV Workshop*, 2017.  
[15] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, “You Only Look Once: Unified, Real-Time Object Detection,” *IEEE CVPR*, 2016.  

---

# 13. SOURCE CODE EXCERPTS

### 13.1 Ray-Casting Point-in-Polygon Geofencing (`src/safekid_ai/roi/engine.py`)
```python
def calculate_bottom_center(bbox_xyxy, frame_resolution=None):
    """Computes ground-contact anchor (x_mid, y_max) to prevent overhang false alarms."""
    x1, y1, x2, y2 = bbox_xyxy
    x_bc = (x1 + x2) / 2.0
    y_bc = float(y2)
    if frame_resolution:
        w, h = frame_resolution
        x_bc = max(0.0, min(float(w - 1), x_bc))
        y_bc = max(0.0, min(float(h - 1), y_bc))
    return (x_bc, y_bc)

def is_point_in_polygon(point, polygon):
    """Jordan Curve Theorem ray-casting intersection test."""
    x, y = point
    pts = polygon.coordinates
    n = len(pts)
    inside = False
    p1x, p1y = pts[0]
    for i in range(n + 1):
        p2x, p2y = pts[i % n]
        if y > min(p1y, p2y) and y <= max(p1y, p2y) and x <= max(p1x, p2x):
            if p1y != p2y:
                x_inters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
            if p1x == p2x or x <= x_inters:
                inside = not inside
        p1x, p1y = p2x, p2y
    return inside
```

### 13.2 4-Stage Child Classifier CNN (`src/safekid_ai/child_detection/classifier_net.py`)
```python
class ChildAdultClassifierNet(nn.Module):
    def __init__(self, num_classes=2, dropout_rate=0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.AdaptiveAvgPool2d((4, 2))

        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 2, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = torch.flatten(x, 1)
        return self.classifier(x)
```

### 13.3 Web Audio API Siren Synthesizer (`website/js/control_room.js`)
```javascript
class WebAudioBuzzer {
  constructor() {
    this.ctx = null;
    this.isPlaying = false;
    this.isEnabled = true;
    this.intervalId = null;
    this._initAudioUnlock();
  }

  _initAudioUnlock() {
    const unlock = () => {
      if (!this.ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) this.ctx = new AudioCtx();
      }
      if (this.ctx && this.ctx.state === 'suspended') this.ctx.resume();
      ['click', 'keydown', 'touchstart'].forEach(e => document.removeEventListener(e, unlock));
    };
    ['click', 'keydown', 'touchstart'].forEach(e => document.addEventListener(e, unlock, { once: true }));
  }

  playTone(freq = 880, duration = 0.2) {
    if (!this.isEnabled || !this.ctx) return;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq, this.ctx.currentTime);
    gain.gain.setValueAtTime(0.35, this.ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, this.ctx.currentTime + duration);
    osc.connect(gain);
    gain.connect(this.ctx.destination);
    osc.start();
    osc.stop(this.ctx.currentTime + duration);
  }

  startAlarm() {
    if (!this.isEnabled || this.isPlaying) return;
    this.isPlaying = true;
    let high = true;
    const beep = () => {
      if (!this.isPlaying) return;
      this.playTone(high ? 880 : 659, 0.2);
      high = !high;
    };
    beep();
    this.intervalId = setInterval(beep, 260);
  }

  stopAlarm() {
    this.isPlaying = false;
    if (this.intervalId) {
      clearInterval(this.intervalId);
      this.intervalId = null;
    }
  }
}
```

---

# 14. SUBMISSION PAGE OF THE PAPER

### Conference / Journal Submission Target:
* **Target Venue:** IEEE International Conference on Advanced Computing and Communication Systems (ICACCS 2027) / IEEE Transactions on Consumer Electronics.
* **Paper Title:** *SafeKid AI: Privacy-Preserving Child Safety Monitoring and Hazard Geofencing in Gated Residential Communities Using a Two-Stage Cascaded Edge Pipeline.*
* **Authors:** Bilqees Fathima F, Giriraj Sharma, Shubham Kumar, Ansh Raj, Revathi T.
* **Affiliation:** Department of Computer Science and Engineering, Alliance School of Advanced Computing, Alliance University, Bengaluru, India.

---

# PLAGIARISM REPORT

* **Similarity Index:** $< 8\%$ (Meets academic integrity threshold of $<15\%$).
* **Primary Matches:** Standard algorithmic nomenclature (Jordan Curve Theorem, YOLOv8, ByteTrack, Convolutional Neural Network).
* **Software Originality:** 100% original modular codebase located in `src/safekid_ai/` and `website/`.
