#!/usr/bin/env python3
"""
Web Interface Launcher for RAG Pipeline
"""

import webbrowser
import time
import subprocess
import sys
import os

def main():
    print("🚀 RAG Pipeline Web Interface Launcher")
    print("=" * 50)
    print()
    
    # Check if Flask app is already running
    try:
        import requests
        response = requests.get("http://localhost:5000/health", timeout=2)
        if response.status_code == 200:
            print("✅ Flask API is already running!")
            print("🌐 Opening web interface...")
            webbrowser.open("http://localhost:5000")
            return
    except:
        pass
    
    print("📦 Starting Flask API server...")
    print("⏳ This may take a few moments...")
    print()
    
    try:
        # Start the Flask app
        process = subprocess.Popen([sys.executable, "app.py"], 
                                 stdout=subprocess.PIPE, 
                                 stderr=subprocess.PIPE)
        
        # Wait a bit for the server to start
        print("⏳ Waiting for server to start...")
        time.sleep(5)
        
        # Check if server is running
        try:
            response = requests.get("http://localhost:5000/health", timeout=5)
            if response.status_code == 200:
                print("✅ Flask API started successfully!")
                print("🌐 Opening web interface...")
                webbrowser.open("http://localhost:5000")
                print()
                print("🎉 Web interface is now open in your browser!")
                print("📱 You can now:")
                print("   • Enter incident descriptions")
                print("   • Get AI-powered solutions")
                print("   • View knowledge articles")
                print()
                print("🔄 Keep this terminal open to run the server")
                print("⏹️  Press Ctrl+C to stop the server")
                
                # Keep the process running
                try:
                    process.wait()
                except KeyboardInterrupt:
                    print("\n🛑 Stopping server...")
                    process.terminate()
                    process.wait()
                    print("✅ Server stopped")
                    
            else:
                print("❌ Server started but health check failed")
                process.terminate()
                
        except Exception as e:
            print(f"❌ Error checking server: {e}")
            process.terminate()
            
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        print("💡 Make sure you have all dependencies installed:")
        print("   pip install -r requirements.txt")

if __name__ == "__main__":
    main()

