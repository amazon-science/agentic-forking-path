FROM python:3.11-slim

WORKDIR /workspace

# Install system dependencies, Vim, and Emacs (no GUI)
RUN apt-get update && apt-get install -y \
    build-essential \
    vim \
    emacs-nox \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python requirements
COPY docker-requirements.txt .
RUN pip install --no-cache-dir -r docker-requirements.txt

# Copy data files into the container
COPY data/ /workspace/data/

# Install Inspect tool support so bash_session/python_session work in sandbox
# See error: "The bash session service was not found ..." and
# https://pypi.org/project/inspect-tool-support/
ENV PATH="$PATH:/opt/inspect_tool_support/bin"
RUN python -m venv /opt/inspect_tool_support \
    && /opt/inspect_tool_support/bin/pip install --no-cache-dir inspect-tool-support \
    && /opt/inspect_tool_support/bin/inspect-tool-support post-install
