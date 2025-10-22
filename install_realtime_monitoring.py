"""
Installation script for real-time network monitoring dependencies
"""

import subprocess
import sys
import os
import platform

def install_package(package):
    """Install a package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ Failed to install {package}")
        return False

def check_admin_privileges():
    """Check if running with administrator privileges"""
    try:
        if platform.system() == "Windows":
            import ctypes
            return ctypes.windll.shell32.IsUserAnAdmin()
        else:
            return os.geteuid() == 0
    except:
        return False

def main():
    print("🚀 Installing Real-time Network Monitoring Dependencies")
    print("=" * 60)
    
    # Check admin privileges
    if not check_admin_privileges():
        print("⚠️  WARNING: Administrator privileges may be required for network monitoring")
        print("   Consider running as administrator/root for full functionality")
        print()
    
    # Required packages
    packages = [
        "scapy",
        "psutil", 
        "requests",
        "sqlite3"  # Usually built-in, but just in case
    ]
    
    print("📦 Installing required packages...")
    
    success_count = 0
    for package in packages:
        print(f"\n📥 Installing {package}...")
        if install_package(package):
            success_count += 1
    
    print("\n" + "=" * 60)
    print(f"✅ Installation complete: {success_count}/{len(packages)} packages installed")
    
    if success_count == len(packages):
        print("\n🎉 All dependencies installed successfully!")
        print("\n📋 Next steps:")
        print("1. Restart your application")
        print("2. Navigate to 'Live Network Monitoring' page")
        print("3. Configure monitoring settings")
        print("4. Start real-time monitoring")
        
        print("\n⚠️  Important notes:")
        print("- Network monitoring requires administrator/root privileges")
        print("- Some antivirus software may flag network monitoring tools")
        print("- Ensure your firewall allows the monitoring application")
        
    else:
        print("\n❌ Some packages failed to install")
        print("Please install them manually:")
        failed_packages = packages[success_count:]
        for package in failed_packages:
            print(f"   pip install {package}")
    
    print("\n🔧 Platform-specific notes:")
    if platform.system() == "Windows":
        print("- Windows: May need to install Npcap or WinPcap for packet capture")
        print("- Run Command Prompt as Administrator")
    elif platform.system() == "Linux":
        print("- Linux: May need to install libpcap-dev")
        print("- Run with sudo for network interface access")
    elif platform.system() == "Darwin":
        print("- macOS: May need to install libpcap")
        print("- Run with sudo for network interface access")

if __name__ == "__main__":
    main()