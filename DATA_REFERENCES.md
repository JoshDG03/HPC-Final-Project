# Data sources and references

The official training and testing CSVs were obtained from the university's anonymous SharePoint distribution on 12 December 2026. Source URLs, file hashes, actual row counts, label frequencies, full column schema and missing counts are saved in artifacts/metadata.json and the evidence ZIP. Local searches preceded download. The official site grants perpetual academic research use and requests citation of the five publications below. [UNSW-NB15 dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

1. Nour Moustafa and Jill Slay. UNSW-NB15, a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set). Military Communications and Information Systems Conference, 2015.
2. Nour Moustafa and Jill Slay. The evaluation of Network Anomaly Detection Systems, statistical analysis of the UNSW-NB15 data set and the comparison with the KDD99 data set. Information Security Journal, 2016.
3. Nour Moustafa et al. Novel geometric area analysis technique for anomaly detection using trapezoidal area estimation on large-scale networks. IEEE Transactions on Big Data, 2017.
4. Nour Moustafa et al. Big data analytics for intrusion detection system, statistical decision-making using finite Dirichlet mixture models. Data Analytics and Decision Support for Cybersecurity, Springer, 2017, pp. 127–156.
5. Mohanad Sarhan, Siamak Layeghy, Nour Moustafa and Marius Portmann. NetFlow Datasets for Machine Learning-Based Network Intrusion Detection Systems. Big Data Technologies and Applications, 2020 conference proceedings.

Publication identities above follow the official dataset page. They provide dataset attribution. This implementation follows the supplied project brief and course materials.

Wilson Rivera, University of Puerto Rico, Lectures 5 and 6, OpenMP, pp. 2–4 and pp. 2–3, cover loop work sharing, omp_get_wtime and scheduling. Lecture 7, MPI, slides 25–32, 39–40 and 53, covers collectives, variable counts/displacements and MPI_Wtime. Lecture 9, CUDA, pp. 13, 15–17 and 31, covers indexing, memory management and synchronized event timing. The supplied PDFs were extracted locally and the relevant sections were read.

Victor Eijkhout. Parallel Programming in MPI and OpenMP, The Art of HPC volume 2, second edition 2022, formatted 14 January 2024. Sections 3.9, pp. 69–73, and 15.6.1, pp. 308–310, cover vector collectives, buffer counts and elapsed-time aggregation. The supplied book was inspected locally. [Author's HTML edition](https://theartofhpc.com/pcse/)
