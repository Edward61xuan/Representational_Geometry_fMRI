import os
from os.path import join
import getpass
user = getpass.getuser()

ROOTDIR = os.path.abspath(join(os.path.dirname( __file__ ), '..'))

# Default paths
# RESULTROOT 	 = join(ROOTDIR, 'results/test') # Directory for storing results
# WEIGHTROOT 	 = join(ROOTDIR, 'regr-weights/test' ) # Directory for storing regression weights
# DATAROOT	 = join(ROOTDIR, 'data')
# ACTVROOT     = join(ROOTDIR, 'model-actv/test') # Directory for storing model activations
# LOGROOT      = join(ROOTDIR, 'logs/test') # Directory for storing logs
# ANALYSISROOT = join(ROOTDIR, 'analysis/test') # Directory for storing analysis results

RESULTROOT 	 = join(ROOTDIR, 'results/checkpoints') # Directory for storing results
WEIGHTROOT 	 = join(ROOTDIR, 'regr-weights/checkpoints' ) # Directory for storing regression weights
DATAROOT	 = join(ROOTDIR, 'data')
# ACTVROOT     = join(ROOTDIR, 'model-actv/checkpoints') # Directory for storing model activations
ACTVROOT     = '/mnt/data/lyx/drive_suppress_brains/model-actv/checkpoints' # Directory for storing model activations
LOGROOT      = join(ROOTDIR, 'logs/checkpoints') # Directory for storing logs
ANALYSISROOT = join(ROOTDIR, 'analysis/checkpoints') # Directory for storing analysis results

# Generate each of these directories if they don't already exist
if not os.path.exists(RESULTROOT):
    os.makedirs(RESULTROOT)
    print(f'Created RESULTROOT: {RESULTROOT}')
if not os.path.exists(WEIGHTROOT):
    os.makedirs(WEIGHTROOT)
    print(f'Created WEIGHTROOT: {WEIGHTROOT}')
if not os.path.exists(DATAROOT):
    os.makedirs(DATAROOT)
    print(f'Created DATAROOT: {DATAROOT}')
if not os.path.exists(ACTVROOT):
    os.makedirs(ACTVROOT)
    print(f'Created ACTVROOT: {ACTVROOT}')
if not os.path.exists(LOGROOT):
    os.makedirs(LOGROOT)
    print(f'Created LOGROOT: {LOGROOT}')
