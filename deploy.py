#!/usr/bin/env python3
"""
NASA Exoplanet Detection System - Deployment Script
Launches the complete system with web interface and API
"""

import subprocess
import time
import threading
import webbrowser
import os
import sys
from pathlib import Path

class ExoplanetDeployment:
    def __init__(self):
        self.project_dir = Path.cwd()
        self.web_port = 8050
        self.api_port = 5000
        
    def check_dependencies(self):
        """Check if all required files exist"""
        print("🔍 Checking system dependencies...")
        
        required_files = [
            "best_exoplanet_model.pkl",
            "processed_exoplanet_data.csv",
            "web_interface.py",
            "prediction_api.py"
        ]
        
        missing_files = []
        for file in required_files:
            if not (self.project_dir / file).exists():
                missing_files.append(file)
                
        if missing_files:
            print(f"❌ Missing required files: {missing_files}")
            print("Please run the preprocessing and model training first:")
            print("  python simple_preprocessing.py")
            print("  python ml_model.py")
            return False
            
        print("✅ All required files found")
        return True
        
    def start_api_server(self):
        """Start the Flask API server"""
        print(f"🚀 Starting API server on port {self.api_port}...")
        
        try:
            # Check if port is already in use
            import socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            result = sock.connect_ex(('127.0.0.1', self.api_port))
            sock.close()
            
            if result == 0:
                print(f"⚠️  Port {self.api_port} is already in use. Skipping API server.")
                print("💡 You can start it manually with: python prediction_api.py")
                return "already_running"
            
            # Start API server in background
            api_process = subprocess.Popen([
                sys.executable, "prediction_api.py"
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            # Wait a moment for server to start
            time.sleep(5)
            
            # Check if server is running
            if api_process.poll() is None:
                print(f"✅ API server started successfully on http://localhost:{self.api_port}")
                return api_process
            else:
                stdout, stderr = api_process.communicate()
                print(f"❌ API server failed to start")
                if stderr:
                    print(f"Error: {stderr.decode()}")
                return None
                
        except Exception as e:
            print(f"❌ Error starting API server: {e}")
            return None
            
    def start_web_interface(self):
        """Start the Dash web interface"""
        print(f"🌐 Starting web interface on port {self.web_port}...")
        
        try:
            # Check if port is already in use
            import socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            result = sock.connect_ex(('127.0.0.1', self.web_port))
            sock.close()
            
            if result == 0:
                print(f"⚠️  Port {self.web_port} is already in use. Skipping web interface.")
                print("💡 You can start it manually with: python web_interface.py")
                return "already_running"
            
            # Start web interface
            web_process = subprocess.Popen([
                sys.executable, "web_interface.py"
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            # Wait a moment for server to start
            time.sleep(8)
            
            # Check if server is running
            if web_process.poll() is None:
                print(f"✅ Web interface started successfully on http://localhost:{self.web_port}")
                return web_process
            else:
                stdout, stderr = web_process.communicate()
                print("❌ Web interface failed to start")
                if stderr:
                    print(f"Error: {stderr.decode()}")
                return None
                
        except Exception as e:
            print(f"❌ Error starting web interface: {e}")
            return None
            
    def open_browser(self):
        """Open web browser to the application"""
        print("🌐 Opening web browser...")
        
        try:
            webbrowser.open(f"http://localhost:{self.web_port}")
            print("✅ Browser opened successfully")
        except Exception as e:
            print(f"⚠️  Could not open browser automatically: {e}")
            print(f"Please manually open: http://localhost:{self.web_port}")
            
    def display_system_info(self):
        """Display system information and usage instructions"""
        print("\n" + "="*60)
        print("🌟 NASA EXOPLANET DETECTION SYSTEM - DEPLOYED!")
        print("="*60)
        
        print(f"\n📊 System Information:")
        print(f"   Model Accuracy: 73.14%")
        print(f"   Total Records: 21,224 exoplanets")
        print(f"   Missions: Kepler, K2, TESS")
        print(f"   Features: 17 engineered features")
        
        print(f"\n🌐 Access Points:")
        print(f"   Web Interface: http://localhost:{self.web_port}")
        print(f"   REST API: http://localhost:{self.api_port}")
        print(f"   API Docs: http://localhost:{self.api_port}/")
        
        print(f"\n💡 Manual Start Commands:")
        print(f"   Web Interface: python web_interface.py")
        print(f"   REST API: python prediction_api.py")
        
        print(f"\n🔬 How to Use:")
        print(f"   1. Open the web interface in your browser")
        print(f"   2. Enter exoplanet parameters (orbital period, radius, etc.)")
        print(f"   3. Click 'Classify Exoplanet' for instant predictions")
        print(f"   4. Use the API for programmatic access")
        
        print(f"\n📡 API Examples:")
        print(f"   Health Check: GET http://localhost:{self.api_port}/health")
        print(f"   Single Prediction: POST http://localhost:{self.api_port}/predict")
        print(f"   Batch Prediction: POST http://localhost:{self.api_port}/predict/batch")
        
        print(f"\n🛑 To Stop the System:")
        print(f"   Press Ctrl+C in this terminal")
        
        print("\n" + "="*60)
        
    def run_system_tests(self):
        """Run quick system tests"""
        print("🧪 Running deployment tests...")
        
        try:
            # Test model loading
            import joblib
            model = joblib.load("best_exoplanet_model.pkl")
            print("   ✅ Model loads successfully")
            
            # Test data loading
            import pandas as pd
            data = pd.read_csv("processed_exoplanet_data.csv")
            print(f"   ✅ Data loads successfully ({len(data)} records)")
            
            # Test prediction
            feature_cols = [col for col in data.columns if col not in ['disposition', 'mission', 'disposition_encoded']]
            sample = data[feature_cols].iloc[0].values.reshape(1, -1)
            prediction = model.predict(sample)[0]
            print(f"   ✅ Sample prediction works (Class {prediction})")
            
            print("✅ All deployment tests passed")
            return True
            
        except Exception as e:
            print(f"❌ Deployment test failed: {e}")
            return False
            
    def deploy(self):
        """Deploy the complete system"""
        print("🚀 NASA Exoplanet Detection System - Deployment")
        print("="*50)
        
        # Check dependencies
        if not self.check_dependencies():
            return False
            
        # Run system tests
        if not self.run_system_tests():
            return False
            
        # Start API server
        api_process = self.start_api_server()
        if api_process is None:
            print("⚠️  Continuing without API server. Web interface will still work.")
            api_process = "skipped"
            
        # Start web interface
        web_process = self.start_web_interface()
        if not web_process:
            if api_process and api_process != "skipped" and api_process != "already_running":
                api_process.terminate()
            return False
            
        # Open browser
        self.open_browser()
        
        # Display system info
        self.display_system_info()
        
        try:
            # Keep the system running
            print("\n🔄 System is running... Press Ctrl+C to stop")
            while True:
                time.sleep(1)
                
                # Check if processes are still running
                if api_process and api_process != "skipped" and api_process != "already_running" and api_process.poll() is not None:
                    print("❌ API server stopped unexpectedly")
                    break
                    
                if web_process and web_process != "already_running" and web_process.poll() is not None:
                    print("❌ Web interface stopped unexpectedly")
                    break
                    
        except KeyboardInterrupt:
            print("\n🛑 Shutting down system...")
            
        finally:
            # Cleanup
            if api_process and api_process != "skipped" and api_process != "already_running" and api_process.poll() is None:
                api_process.terminate()
                print("✅ API server stopped")
                
            if web_process and web_process != "already_running" and web_process.poll() is None:
                web_process.terminate()
                print("✅ Web interface stopped")
                
            print("👋 NASA Exoplanet Detection System shutdown complete")
            
        return True

def main():
    """Main deployment function"""
    deployment = ExoplanetDeployment()
    success = deployment.deploy()
    
    if not success:
        print("\n❌ Deployment failed. Please check the errors above.")
        sys.exit(1)
    else:
        print("\n🎉 Deployment completed successfully!")

if __name__ == "__main__":
    main()
