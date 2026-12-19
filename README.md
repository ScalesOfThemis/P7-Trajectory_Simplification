# P7-Trajectory_Simplification

## How to run

Dowload Geolife dataset and extract to the data folder

Run preprocessing_trajs.py to extract relevant data

Run python -m Polynomial_trajectory_simplification.simplify_trajectories to create simplified trajectories

Run streamlit run frontendStreamlit.py

### Acknowledgements

The preprocessing script used in this project is based on the implementation provided by the EB-OTS project.

Original repository: [https://github.com/yumengs-exp/MLSimp](https://github.com/zhengwang125/EB-OTS)

Original paper:

Song, Y., Gu, Y., Li, T., Li, Y., Jensen, C. S., and Ge, Y. (2024). *Quantifying Point Contributions: A Lightweight Framework for Efficient and Effective Query-Driven Trajectory Simplification*. 


Wang, Z., Long, C., and Zhang, Q. (2021). *Error-Bounded Online Trajectory Simplification with Multi-Agent Reinforcement Learning*.

DOI: https://doi.org/10.1145/3447548.3467351
