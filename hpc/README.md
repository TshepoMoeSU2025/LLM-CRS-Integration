# HPC1 execution

The PBS job files and Python scripts support experiments executed on Stellenbosch University's HPC1 cluster. Each job targets a particular experimental condition. Before submission, configure dataset and output paths, the Python environment, the queue, GPU resources and wall-time for your account and the current cluster configuration. Submit only the relevant job using `qsub <job.pbs>`. Use the saved outputs as inputs to the corresponding evaluation scripts.
