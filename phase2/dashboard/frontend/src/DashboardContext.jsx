import { createContext, useContext } from "react";
export const DashboardContext = createContext(null);
export function useDashboard() {
  const value = useContext(DashboardContext);
  if (!value) throw new Error("Dashboard provider is missing");
  return value;
}
