import React from 'react';
import Detector from './components/Detector';

function App() {
  return (
    <div className="app-container">
      <header>
        <h1>Fruit Quality AI</h1>
        <p className="subtitle">Real-time object detection for fresh and rotten fruits</p>
      </header>
      
      <main>
        <Detector />
      </main>
    </div>
  );
}

export default App;
