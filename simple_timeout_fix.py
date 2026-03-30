#!/usr/bin/env python3
"""
Simple, targeted fix for Bedrock timeout issues.
This patches the HTTP client directly at the aiohttp level.
"""

import os
import asyncio


def patch_aiohttp_directly():
    """Patch aiohttp to have very long timeouts for all HTTP operations."""
    
    # Get timeout values - using DeepSeek-friendly defaults
    READ_TIMEOUT = int(os.environ.get("BEDROCK_READ_TIMEOUT", "10800"))  # 3 hours (DeepSeek needs this)
    CONNECT_TIMEOUT = int(os.environ.get("BEDROCK_CONNECT_TIMEOUT", "180"))  # 3 minutes
    
    try:
        import aiohttp
        from aiohttp import ClientTimeout, ClientSession
        
        # Store original ClientSession.__init__
        _original_session_init = ClientSession.__init__
        
        def patched_session_init(self, *args, **kwargs):
            # Set very long timeouts for any ClientSession
            if 'timeout' not in kwargs:
                kwargs['timeout'] = ClientTimeout(
                    total=READ_TIMEOUT,
                    connect=CONNECT_TIMEOUT,
                    sock_connect=CONNECT_TIMEOUT,
                    sock_read=READ_TIMEOUT
                )
            else:
                # Merge with existing timeout, preferring our longer values
                existing = kwargs['timeout']
                if hasattr(existing, 'total') and (existing.total is None or existing.total < READ_TIMEOUT):
                    kwargs['timeout'] = ClientTimeout(
                        total=READ_TIMEOUT,
                        connect=max(existing.connect or CONNECT_TIMEOUT, CONNECT_TIMEOUT),
                        sock_connect=max(existing.sock_connect or CONNECT_TIMEOUT, CONNECT_TIMEOUT),  
                        sock_read=max(existing.sock_read or READ_TIMEOUT, READ_TIMEOUT)
                    )
            
            return _original_session_init(self, *args, **kwargs)
        
        # Apply patch
        ClientSession.__init__ = patched_session_init
        
        print(f"✓ Applied aiohttp ClientSession timeout patch (read={READ_TIMEOUT}s, connect={CONNECT_TIMEOUT}s)")
        return True
        
    except ImportError:
        print("✗ aiohttp not available")
        return False


def patch_aiobotocore_timeout():
    """Patch aiobotocore's HTTP session creation."""
    
    READ_TIMEOUT = int(os.environ.get("BEDROCK_READ_TIMEOUT", "10800"))  # 3 hours (DeepSeek needs this)
    CONNECT_TIMEOUT = int(os.environ.get("BEDROCK_CONNECT_TIMEOUT", "180"))  # 3 minutes
    
    try:
        import aiobotocore.httpsession
        from aiohttp import ClientTimeout
        
        # Try to find the correct session class
        session_class = None
        for attr_name in ['AIOHTTPSession', 'AioHttpSession', 'HTTPSession']:
            if hasattr(aiobotocore.httpsession, attr_name):
                session_class = getattr(aiobotocore.httpsession, attr_name)
                break
        
        if session_class is None:
            print("✗ Could not find aiobotocore HTTP session class")
            return False
        
        # Store original session.__init__
        _original_aio_init = session_class.__init__
        
        def patched_aio_init(self, *args, **kwargs):
            # Call original init first
            result = _original_aio_init(self, *args, **kwargs)
            
            # Override the timeout after initialization
            if hasattr(self, '_timeout'):
                self._timeout = ClientTimeout(
                    total=READ_TIMEOUT,
                    connect=CONNECT_TIMEOUT,
                    sock_connect=CONNECT_TIMEOUT,
                    sock_read=READ_TIMEOUT
                )
            
            return result
        
        # Apply patch
        session_class.__init__ = patched_aio_init
        
        print(f"✓ Applied aiobotocore HTTP session timeout patch")
        return True
        
    except (ImportError, AttributeError) as e:
        print(f"✗ aiobotocore patch failed: {e}")
        return False


# Apply patches immediately
success1 = patch_aiohttp_directly()

# Make aiobotocore patch optional - don't fail if it doesn't work
try:
    success2 = patch_aiobotocore_timeout()
except Exception as e:
    print(f"⚠️  aiobotocore patch failed (continuing anyway): {e}")
    success2 = False

if success1:
    print("✓ Simple timeout fix applied successfully! (aiohttp patched)")
elif success2:
    print("✓ Simple timeout fix applied successfully! (aiobotocore patched)")
else:
    print("⚠️  Some timeout patches failed, but this may still work")