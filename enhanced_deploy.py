#!/usr/bin/env python3
"""
NASA Exoplanet Detection System - Enhanced Deployment Script
Deploy the complete system with all additional features
"""

import subprocess
import time
import webbrowser
import os
import sys
from pathlib import Path
import threading
import signal

class EnhancedDeployment:
    def __init__(self):
        self.processes = []
        self.ports = {
            'web_interface': 8050,
            'api': 5000,
            'model_comparison': 8051,
            'data_explorer': 8052,
            'prediction_history': 8053,
            'educational_tutorials': 8054
        }
        
    def check_dependencies(self):
        """Check if all required dependencies are installed"""
        print("🔍 Checking dependencies...")
        
        required_packages = [
            'dash', 'plotly', 'pandas', 'numpy', 'scikit-learn', 
            'flask', 'joblib', 'seaborn', 'matplotlib'
        ]
        
        missing_packages = []
        for package in required_packages:
            try:
                __import__(package)
                print(f"   ✅ {package}")
            except ImportError:
                missing_packages.append(package)
                print(f"   ❌ {package}")
        
        if missing_packages:
            print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
            print("💡 Install with: pip install " + " ".join(missing_packages))
            return False
        
        print("✅ All dependencies are installed!")
        return True
        
    def check_files(self):
        """Check if all required files exist"""
        print("\n🔍 Checking required files...")
        
        required_files = [
            'best_exoplanet_model.pkl',
            'processed_exoplanet_data.csv',
            'web_interface.py',
            'prediction_api.py',
            'advanced_visualizations.py',
            'model_comparison_dashboard.py',
            'data_explorer.py',
            'prediction_history.py',
            'educational_tutorials.py'
        ]
        
        missing_files = []
        for file in required_files:
            if Path(file).exists():
                print(f"   ✅ {file}")
            else:
                missing_files.append(file)
                print(f"   ❌ {file}")
        
        if missing_files:
            print(f"\n⚠️  Missing files: {', '.join(missing_files)}")
            return False
        
        print("✅ All required files are present!")
        return True
        
    def start_process(self, script_name, port, description):
        """Start a process for a specific component"""
        try:
            print(f"🚀 Starting {description} on port {port}...")
            process = subprocess.Popen([
                sys.executable, script_name
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            self.processes.append({
                'process': process,
                'name': description,
                'port': port,
                'script': script_name
            })
            
            # Give the process time to start
            time.sleep(2)
            
            # Check if process is still running
            if process.poll() is None:
                print(f"   ✅ {description} started successfully")
                return True
            else:
                stdout, stderr = process.communicate()
                print(f"   ❌ {description} failed to start")
                print(f"   Error: {stderr.decode()}")
                return False
                
        except Exception as e:
            print(f"   ❌ Error starting {description}: {e}")
            return False
            
    def start_all_services(self):
        """Start all services"""
        print("\n🚀 Starting all services...")
        
        services = [
            ('prediction_api.py', self.ports['api'], 'REST API'),
            ('web_interface.py', self.ports['web_interface'], 'Web Interface'),
            ('model_comparison_dashboard.py', self.ports['model_comparison'], 'Model Comparison Dashboard'),
            ('data_explorer.py', self.ports['data_explorer'], 'Data Explorer'),
            ('prediction_history.py', self.ports['prediction_history'], 'Prediction History'),
            ('educational_tutorials.py', self.ports['educational_tutorials'], 'Educational Tutorials')
        ]
        
        started_services = []
        
        for script, port, description in services:
            if self.start_process(script, port, description):
                started_services.append((description, port))
            else:
                print(f"⚠️  Skipping {description} due to startup failure")
        
        return started_services
        
    def open_browser_tabs(self, services):
        """Open browser tabs for all services"""
        print("\n🌐 Opening browser tabs...")
        
        for description, port in services:
            url = f"http://localhost:{port}"
            try:
                webbrowser.open_new_tab(url)
                print(f"   ✅ Opened {description}: {url}")
                time.sleep(1)  # Small delay between opening tabs
            except Exception as e:
                print(f"   ❌ Failed to open {description}: {e}")
                
    def create_system_overview(self, services):
        """Create system overview display"""
        print("\n" + "="*80)
        print("🌟 NASA EXOPLANET DETECTION SYSTEM - ENHANCED DEPLOYMENT")
        print("="*80)
        
        print("\n📊 SYSTEM OVERVIEW:")
        print(f"   • Total Services: {len(services)}")
        print(f"   • Model Accuracy: 73.14%")
        print(f"   • Dataset Size: 21,224 exoplanet records")
        print(f"   • Missions: Kepler, K2, TESS")
        
        print("\n🌐 AVAILABLE SERVICES:")
        for description, port in services:
            print(f"   • {description}: http://localhost:{port}")
        
        print("\n🎯 FEATURES:")
        print("   • Interactive Web Interface")
        print("   • REST API for programmatic access")
        print("   • Model Comparison Dashboard")
        print("   • Advanced Data Explorer")
        print("   • Prediction History & Export")
        print("   • Educational Tutorials")
        print("   • Advanced Visualizations")
        print("   • Statistical Analysis")
        
        print("\n📚 USAGE GUIDES:")
        print("   • Web Interface: Enter parameters and get instant predictions")
        print("   • API: Use for batch processing and integration")
        print("   • Model Comparison: Compare different ML algorithms")
        print("   • Data Explorer: Filter and analyze the dataset")
        print("   • Prediction History: Track and export your predictions")
        print("   • Educational Tutorials: Learn about exoplanet detection")
        
        print("\n🛑 TO STOP ALL SERVICES:")
        print("   Press Ctrl+C or close this terminal window")
        
        print("\n" + "="*80)
        
    def monitor_services(self):
        """Monitor running services"""
        print("\n👀 Monitoring services... (Press Ctrl+C to stop all)")
        
        try:
            while True:
                time.sleep(10)
                
                # Check if any process has died
                for service in self.processes[:]:
                    if service['process'].poll() is not None:
                        print(f"⚠️  {service['name']} has stopped unexpectedly")
                        self.processes.remove(service)
                
                if not self.processes:
                    print("❌ All services have stopped")
                    break
                    
        except KeyboardInterrupt:
            print("\n🛑 Shutting down all services...")
            self.stop_all_services()
            
    def stop_all_services(self):
        """Stop all running services"""
        print("\n🛑 Stopping all services...")
        
        for service in self.processes:
            try:
                print(f"   Stopping {service['name']}...")
                service['process'].terminate()
                service['process'].wait(timeout=5)
                print(f"   ✅ {service['name']} stopped")
            except subprocess.TimeoutExpired:
                print(f"   ⚠️  Force killing {service['name']}...")
                service['process'].kill()
            except Exception as e:
                print(f"   ❌ Error stopping {service['name']}: {e}")
        
        self.processes.clear()
        print("✅ All services stopped")
        
    def run_enhanced_deployment(self):
        """Run the enhanced deployment"""
        print("🌟 NASA Exoplanet Detection System - Enhanced Deployment")
        print("="*60)
        
        # Check dependencies
        if not self.check_dependencies():
            print("\n❌ Please install missing dependencies before continuing")
            return False
            
        # Check files
        if not self.check_files():
            print("\n❌ Please ensure all required files are present")
            return False
            
        # Start all services
        services = self.start_all_services()
        
        if not services:
            print("\n❌ No services started successfully")
            return False
            
        # Create system overview
        self.create_system_overview(services)
        
        # Open browser tabs
        self.open_browser_tabs(services)
        
        # Monitor services
        self.monitor_services()
        
        return True

def main():
    """Main function"""
    deployment = EnhancedDeployment()
    
    try:
        success = deployment.run_enhanced_deployment()
        if success:
            print("\n🎉 Enhanced deployment completed successfully!")
        else:
            print("\n❌ Enhanced deployment failed")
            sys.exit(1)
    except Exception as e:
        print(f"\n❌ Deployment error: {e}")
        deployment.stop_all_services()
        sys.exit(1)

if __name__ == "__main__":
    main()
