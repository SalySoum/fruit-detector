import React, { useState, useEffect, useRef, useCallback } from 'react';
import { loadModel, detectImage } from '../utils/detect';

const Detector = () => {
  const [modelLoaded, setModelLoaded] = useState(false);
  const [loading, setLoading] = useState(true);
  const [mode, setMode] = useState('image'); // 'image' or 'camera'
  const [imageSrc, setImageSrc] = useState(null);
  const [detections, setDetections] = useState([]);
  const [confidence, setConfidence] = useState(0.25);
  const [cameraActive, setCameraActive] = useState(false);
  
  const videoRef = useRef(null);
  const imageRef = useRef(null);
  const canvasRef = useRef(null);
  const animationRef = useRef(null);
  const streamRef = useRef(null);
  const lastDetectTimeRef = useRef(0);

  useEffect(() => {
    loadModel().then((success) => {
      setModelLoaded(success);
      setLoading(false);
    });
    
    return () => {
      stopCamera();
    };
  }, []);

  const handleImageUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      if (cameraActive) stopCamera();
      setMode('image');
      setDetections([]);
      setImageSrc(URL.createObjectURL(file));
      // Clear canvas
      if (canvasRef.current) {
        const ctx = canvasRef.current.getContext('2d');
        ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      }
    }
  };

  const handleImageLoad = async () => {
    if (imageRef.current && canvasRef.current && modelLoaded) {
      setLoading(true);
      try {
        const results = await detectImage(imageRef.current, canvasRef.current, confidence);
        setDetections(results);
      } catch (err) {
        console.error('Detection failed:', err);
      }
      setLoading(false);
    }
  };

  const startCamera = async () => {
    setMode('camera');
    setImageSrc(null);
    setDetections([]);
    setCameraActive(true);
    
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ 
          video: { 
            facingMode: "environment", 
            width: { ideal: 1280 }, 
            height: { ideal: 720 } 
          } 
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play();
        }
      } catch (err) {
        console.error("Error accessing camera:", err);
        alert("Accès caméra refusé ou non disponible.");
        setCameraActive(false);
      }
    }
  };

  const stopCamera = () => {
    setCameraActive(false);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
      animationRef.current = null;
    }
  };

  const detectFrame = useCallback(async () => {
    if (!cameraActive) return;

    const now = performance.now();
    // Throttle detection to max ~5 FPS to avoid queuing up inference
    if (now - lastDetectTimeRef.current >= 200) {
      if (videoRef.current && videoRef.current.readyState >= 2 && canvasRef.current && modelLoaded) {
        lastDetectTimeRef.current = now;
        const results = await detectImage(videoRef.current, canvasRef.current, confidence);
        if (results && results.length > 0) {
          setDetections(results);
        }
      }
    }
    animationRef.current = requestAnimationFrame(detectFrame);
  }, [modelLoaded, confidence, cameraActive]);

  const handleVideoPlay = () => {
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
    }
    detectFrame();
  };

  // Re-detect on confidence change for image mode
  useEffect(() => {
    if (mode === 'image' && imageSrc && imageRef.current && canvasRef.current && modelLoaded) {
      const rerun = async () => {
        const results = await detectImage(imageRef.current, canvasRef.current, confidence);
        setDetections(results);
      };
      rerun();
    }
  }, [confidence, modelLoaded]);

  const getStatusLabel = (className) => {
    return className.startsWith('fresh') ? 'Frais' : 'Pourri';
  };

  const getStatusColor = (className) => {
    return className.startsWith('fresh') ? '#10b981' : '#ef4444';
  };

  return (
    <div className="detector-section">
      <div className="status-badge">
        <div className={`status-dot ${modelLoaded ? 'online' : 'offline'}`}></div>
        {modelLoaded ? 'Modèle prêt' : 'Chargement du modèle...'}
      </div>

      <div className="controls">
        <div className={`btn btn-file ${mode === 'image' ? 'active' : ''}`}>
          <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>
          Charger Image
          <input type="file" accept="image/*" onChange={handleImageUpload} />
        </div>
        
        {!cameraActive ? (
          <button 
            className={`btn ${mode === 'camera' ? 'active' : ''}`}
            onClick={startCamera}
          >
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>
            Caméra Live
          </button>
        ) : (
          <button 
            className="btn btn-stop"
            onClick={stopCamera}
          >
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"/></svg>
            Arrêter
          </button>
        )}
      </div>

      {/* Confidence Slider */}
      <div className="confidence-control">
        <label htmlFor="confidence-slider">
          Seuil de confiance : <strong>{(confidence * 100).toFixed(0)}%</strong>
        </label>
        <input 
          id="confidence-slider"
          type="range" 
          min="0.05" 
          max="0.95" 
          step="0.05" 
          value={confidence}
          onChange={(e) => setConfidence(parseFloat(e.target.value))}
        />
      </div>

      <div className="view-container">
        {loading && (
          <div className="loading-overlay">
            <div className="spinner"></div>
            <p>Traitement en cours...</p>
          </div>
        )}
        
        <div className="canvas-wrapper">
          {/* Camera View */}
          <video 
            ref={videoRef}
            className={mode === 'camera' && cameraActive ? 'active' : ''}
            onPlay={handleVideoPlay}
            playsInline
            muted
          />

          {/* Image View */}
          {mode === 'image' && imageSrc && (
            <img 
              ref={imageRef} 
              src={imageSrc} 
              alt="Upload preview" 
              className="preview"
              onLoad={handleImageLoad}
              crossOrigin="anonymous"
            />
          )}

          {/* Overlay for Bounding Boxes */}
          <canvas ref={canvasRef} className="overlay" />

          {/* Empty State */}
          {!imageSrc && mode === 'image' && (
             <div className="empty-state">
                <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>
                <p>Chargez une image ou démarrez la caméra pour détecter les fruits</p>
             </div>
          )}
        </div>
      </div>

      {/* Detection Results Panel */}
      {detections.length > 0 && (
        <div className="results-panel">
          <h3>
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>
            Résultats ({detections.length} fruit{detections.length > 1 ? 's' : ''} détecté{detections.length > 1 ? 's' : ''})
          </h3>
          <div className="results-grid">
            {detections.map((det, idx) => (
              <div key={idx} className={`result-card ${det.className.startsWith('fresh') ? 'fresh' : 'rotten'}`}>
                <div className="result-header">
                  <span className="result-status" style={{ color: getStatusColor(det.className) }}>
                    {getStatusLabel(det.className)}
                  </span>
                  <span className="result-score">{(det.score * 100).toFixed(1)}%</span>
                </div>
                <div className="result-name">{det.label}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

export default Detector;
