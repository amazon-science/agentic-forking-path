#!/usr/bin/env bash
set -euo pipefail

# Cleanup script to fix permissions on workspace directories
# This ensures directories created by root Docker containers are accessible to the user

echo "Fixing workspace directory permissions..."

WORKSPACES_ROOT=${WORKSPACES_ROOT:-"workspaces"}

if [ -d "$WORKSPACES_ROOT" ]; then
    # Get current user info
    CURRENT_USER=$(whoami)
    CURRENT_GROUP=$(id -gn)
    
    echo "Setting ownership to ${CURRENT_USER}:${CURRENT_GROUP} for ${WORKSPACES_ROOT}/"
    
    # Fix ownership recursively, but only for directories owned by root
    # This preserves any files that might already be owned correctly
    sudo find "$WORKSPACES_ROOT" -user root -exec chown "${CURRENT_USER}:${CURRENT_GROUP}" {} +
    
    echo "Permissions fixed successfully!"
else
    echo "No workspaces directory found, nothing to fix."
fi