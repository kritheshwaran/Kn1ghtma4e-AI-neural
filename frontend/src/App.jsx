import { Navigate, Route, Routes } from 'react-router-dom';

import Layout from './components/layout/Layout.jsx';
import Analysis from './pages/Analysis.jsx';
import Dashboard from './pages/Dashboard.jsx';
import ImportGames from './pages/ImportGames.jsx';
import ModelComparison from './pages/ModelComparison.jsx';
import MyChessProfile from './pages/MyChessProfile.jsx';
import PlayChess from './pages/PlayChess.jsx';

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Dashboard />} />
        <Route path="play" element={<PlayChess />} />
        <Route path="import" element={<ImportGames />} />
        <Route path="analysis" element={<Analysis />} />
        <Route path="profile" element={<MyChessProfile />} />
        <Route path="models" element={<ModelComparison />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}
