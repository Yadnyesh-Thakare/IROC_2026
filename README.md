<div align="center">
  
![Front](DOC_P/LOGO.png)
# IROC 

</div>

**IROC-2026IRoC-U (ISRO Robotics Challenge)** is a national-level student competition organized by the [U R Rao Satellite Centre (URSC)](https://www.ursc.gov.in/) under the Indian Space Research Organisation (ISRO) to engage young engineers in space robotics and planetary exploration.


| YEAR | INTRO | RULE BOOK | Challenge |
| --- | --- | --- | --- |
| [IRoC-U 2024](https://www.ursc.gov.in/IRoC-U2024/index.jsp#main) | Focused on building extra-terrestrial rovers ("Let's build a space robot").| [Click](https://www.ursc.gov.in/IRoC-U2024/challenge.jsp#main) | [Click](https://www.ursc.gov.in/IRoC-U2024/challenge.jsp#main) | 
| [IRoC-U 2025](https://www.ursc.gov.in/IRoC-U2025/index.jsp#main) | Challenged students with autonomous aerial navigation for micro-drones simulating Martian flight without GPS ("Fly me on MARS"). | [Click](https://www.ursc.gov.in/IRoC-U2025/rulebook.jsp#main) | [Click](https://www.ursc.gov.in/IRoC-U2025/challenge.jsp#main) | 
| [IRoC-U 2026](https://www.ursc.gov.in/IRoC-U2026/index.jsp#main) | Centered on “Towards Swarm Expedition: Autonomous Surveyor Challenge for Exploration, Navigation and Dynamics (ASCEND)”, requiring micro-UAV **(Only Single Drone)**, survey, transfer data, and recharge autonomously at base station . | [Click](https://www.ursc.gov.in/IRoC-U2026/rulebook.jsp#main) | [Click](https://www.ursc.gov.in/IRoC-U2026/challenge.jsp#main) | 


### IROC-2025
- [TaemAres_Description] ---> https://drive.google.com/file/d/17FDrEbIm0IxdC7DSrEzdfq-SE-etZ2oC/view?usp=drive_link
- [Video Demonstration]  ---> https://drive.google.com/file/d/1ioCNPwuGKyugktofI9gNkgnuz1UeOkEc/view?usp=drive_link

### IROC-2026
- https://drive.google.com/drive/folders/17m9qbovvHS0LqMVRvw1etUEcNFC9VPUx?usp=drive_link

<div align="center">

| Live Stream for 2025 and 2026 | 
| :---: |
| [2025 and 2026](https://www.youtube.com/@urraosatellitecentre/streams) | 

</div>

--- 

# IROC-2026 Work_Flow

**We started this journey with 10 people and lot of excitement.** 

1. Our first task was to understand the Goal and objective of the competition.
2. Understating the rules and regulation has to be done thoroughly.
> ❗ Rules and Regulation must be understood clearly, if any doubt then mail or post at QnA section.                                                              
> ⭕ Make sure that every management work is started early and get permission of every small things.
3. Our next step was to divide the team into 5 groups according to the objective.
4. Creating **Deadline** is very important for smooth operation.
5. We had given 2-3 weeks for Research and discussion among all team members.
> ⭕ In Discussion every team member must be present to avoid any misinformation. 
6. We also stated making **BOM** in the research period.
7. Maintain **attendance**.

---

<div align="center">

## For more details read this 👇

| Topic | Documentation |
| --- | --- |
| **Base Station** | [Read Guide](BASE_STATION.md) |
| **Image Processing** | [Read Guide](IMAGE_PROCESSING.md) |


</div>

---

# Design 

| Drone | Base |
| --- | --- |
| ![Drone](DOC_P/Drone_Full.png) | ![Base](DOC_P/Base_Full.png) |
| ![Drone1](DOC_P/Drone1.jpeg) | ![Base1](DOC_P/base1.jpeg) |

## OpenCV UAV Alignment

The OpenCV module in `Software_stack/` uses a camera and a reference image
to estimate how far the UAV has drifted from its target position. It uses
AKAZE features and geometric checks to validate reference snapshots, then
matches ORB features in live frames to estimate image offset and provide
real-time alignment guidance.

See the [OpenCV UAV module README](./Software_stack/README.md) for
requirements, build instructions, and tuning guidance.
