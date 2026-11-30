# KBRD on ReDial

`kbrd_crslab_redial_colab.ipynb` installs Miniconda in Colab and builds an isolated Python 3.8 environment for CRSLab (torch 1.8.0, cudatoolkit 11.1 and pyg 2.0.0, the combination recorded in the notebook). It trains KBRD with the CRSLab configuration on ReDial and writes the predictions.

The notebook expects the Google Drive folder `CRS_Dissertation`. The ranked list of KBRD (top 50, after the removal of movies already mentioned) is the candidate pool of the ReDial reranker (Section 3.4.4).
