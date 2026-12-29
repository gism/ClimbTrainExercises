"""Folders the scripts read and write. Change them with environment variables."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
# "data" folder of a full clone of https://github.com/cihataykas/talktofit-3d-exercises
SOURCE = os.path.join(os.path.abspath(os.environ.get('TALKTOFIT', os.path.join(HERE, 'talktofit-3d-exercises'))), 'data', '')
OUT = os.path.join(os.path.abspath(os.environ.get('OUT', os.path.join(HERE, 'out'))), '')
STL = os.environ.get('STL', os.path.join(HERE, 'Hangboard.stl'))
