import { NavLink } from 'react-router-dom';

import { NAV_ITEMS } from './navItems.js';

export default function Sidebar({ open, onClose }) {
  return (
    <>
      {open && (
        <div
          className="fixed inset-0 z-30 bg-black/60 lg:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 shrink-0 transform flex-col border-r border-ink-700 bg-ink-900 p-4 transition-transform lg:static lg:translate-x-0 ${
          open ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="mb-8 flex items-center gap-3 px-2 pt-2">
          <img src="/favicon.svg" alt="" className="h-9 w-9" />
          <div>
            <p className="text-base font-semibold leading-tight text-white">Kn1ghtma4e AI</p>
            <p className="text-xs text-ink-400">Personal chess AI</p>
          </div>
        </div>

        <nav className="flex flex-1 flex-col gap-1" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              onClick={onClose}
              className={({ isActive }) =>
                `rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-ink-700 text-white'
                    : 'text-ink-300 hover:bg-ink-800 hover:text-white'
                }`
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>

        <p className="px-2 text-xs text-ink-400">v0.1.0 · foundation build</p>
      </aside>
    </>
  );
}
